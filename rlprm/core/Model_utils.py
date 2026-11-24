import math
import torch
from torch import nn

class IDInformedModel(nn.Module):
    def __init__(self, model, graph):
        super(IDInformedModel, self).__init__()
        self.model = model
        self.E = len(graph.edges)
        self.ID_v = torch.nn.Parameter(torch.zeros((self.E,), dtype=torch.float64))

    def forward(self, x):
        if x.shape[0]==self.E:
            # print('我知道这是edge咯')
            v_output = self.model(x) + self.ID_v
            # print('v_output',v_output)
        else:
            v_output = self.model(x)
        return v_output

class NestsedModel(nn.Module):
    def __init__(self, model, graph, a=0.01):
        super(NestsedModel, self).__init__()
        self.model = model
        L = len(graph.links)
        self.mu = torch.nn.Parameter(torch.ones((L,), dtype=torch.float64))
        self.a = a

    def forward(self, x):
        v_output = self.model(x)
        mu_clamped = torch.clamp(self.mu, 1-self.a, 1+self.a)
        return v_output, mu_clamped

class CombinedModel(nn.Module):
    def __init__(self, v_model, t_model, gamma_init=[0.0,0.0]):
        super(CombinedModel, self).__init__()
        # 保留原有的 v_model 和 t_model
        self.v_model = v_model
        self.t_model = t_model
        # 将 gamma 初始化为可训练参数
        self.gamma = torch.nn.Parameter(torch.tensor(gamma_init, dtype=torch.float64))
        
    def forward(self, x):
        # 通过 v_model 和 t_model 分别计算输出
        v_output = self.v_model(x)
        t_output = self.t_model(x)
        # 返回 v_model 的输出、t_model 的输出和 gamma
        return v_output, t_output, self.gamma
        
# Trick 8: orthogonal initialization
def orthogonal_init(layer, gain=1.0):
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.constant_(layer.bias, 0)

def build_mlp(input_dim, output_dim, embedding_dims, hidden_dim=64, num_layers=2,
              hidden_activation=nn.Tanh, output_activation=None,use_orthogonal_init=True, gain=0.1, use_bn=False):
    return MLP(input_dim, output_dim, embedding_dims, hidden_dim, num_layers, hidden_activation, output_activation, use_orthogonal_init, gain, use_bn)

class MLP(nn.Module):
    def __init__(self, input_dim, output_dim, embedding_dims, hidden_dim, num_layers, 
                 hidden_activation, output_activation, use_orthogonal_init, gain, use_bn):
        super(MLP, self).__init__()
        self.embedding_dims = embedding_dims
        
        # 处理嵌入维度
        if embedding_dims is not None:
            orig_emb_dim, proj_emb_dim = embedding_dims
            # 调整输入维度
            self.input_dim = input_dim - orig_emb_dim + proj_emb_dim
            # 创建嵌入投影层
            self.emb_proj = nn.Sequential(
                nn.Linear(orig_emb_dim, proj_emb_dim),
                hidden_activation() if hidden_activation else nn.Identity()
            )
            # 初始化投影层
            if use_orthogonal_init:
                orthogonal_init(self.emb_proj[0], gain=gain)
        else:
            self.input_dim = input_dim
            self.emb_proj = None

        self.output_dim = output_dim
        self.hidden_dim = hidden_dim
        
        # 定义MLP的层
        self.layers = []
        if num_layers == 0:
            self._add_layer(self.input_dim, output_dim, use_orthogonal_init, gain)
        else:
            for i in range(num_layers):
                in_dim = self.input_dim if i == 0 else hidden_dim
                out_dim = output_dim if i == num_layers-1 else hidden_dim
                self._add_layer(in_dim, out_dim, use_orthogonal_init, gain)
                if use_bn and out_dim == hidden_dim:
                    self.layers.append(nn.BatchNorm1d(out_dim))

        self.layers = nn.ModuleList(self.layers)
        self.hidden_activation = hidden_activation() if hidden_activation else nn.Identity()
        self.output_activation = output_activation() if output_activation else nn.Identity()
        self.num_layers = num_layers

    def _add_layer(self, in_dim, out_dim, use_orthog, gain):
        layer = nn.Linear(in_dim, out_dim)
        if use_orthog:
            orthogonal_init(layer, gain=gain)
        self.layers.append(layer)

    def forward(self, x):
        # 处理嵌入特征
        if self.emb_proj is not None:
            orig_emb_dim = self.embedding_dims[0]
            # 分割特征
            base_feat = x[:, :-orig_emb_dim]
            emb_feat = x[:, -orig_emb_dim:]
            # 投影嵌入
            proj_emb = self.emb_proj(emb_feat)
            # 合并特征
            x = torch.cat([base_feat, proj_emb], dim=1)

        # 前向传播
        for i, layer in enumerate(self.layers):
            x = layer(x)
            # 应用激活函数（最后一层除外）
            if i < len(self.layers)-1:
                if isinstance(layer, nn.Linear) and self.hidden_activation:
                    x = self.hidden_activation(x)
                elif isinstance(layer, nn.BatchNorm1d):
                    continue  # BN后不接激活

        if self.output_activation:
            x = self.output_activation(x)
        return x.squeeze()

def build_resmlp(input_dim, output_dim, embedding_dims, hidden_dim=64, num_layers=2,
              hidden_activation=nn.Tanh, output_activation=None,use_orthogonal_init=True, gain=0.1, use_bn=False):
    return ResidualMLP(input_dim, output_dim, embedding_dims, hidden_dim, num_layers, hidden_activation, output_activation, use_orthogonal_init, gain, use_bn)

class ResidualMLP(nn.Module):
    def __init__(self, input_dim, output_dim, embedding_dims, hidden_dim, num_layers,
                 hidden_activation, output_activation, use_orthogonal_init, gain, use_bn):
        super(ResidualMLP, self).__init__()
        self.embedding_dims = embedding_dims
        
        # 处理嵌入维度
        if embedding_dims is not None:
            orig_emb_dim, proj_emb_dim = embedding_dims
            # 调整输入维度
            self.input_dim = input_dim - orig_emb_dim + proj_emb_dim
            # 创建嵌入投影层
            self.emb_proj = nn.Sequential(
                nn.Linear(orig_emb_dim, proj_emb_dim),
                hidden_activation() if hidden_activation else nn.Identity()
            )
            # 初始化投影层
            if use_orthogonal_init:
                orthogonal_init(self.emb_proj[0], gain=gain)
        else:
            self.input_dim = input_dim
            self.emb_proj = None

        self.output_dim = output_dim
        self.hidden_dim = hidden_dim
        self.hidden_activation = hidden_activation
        self.output_activation = output_activation
        self.num_layers = num_layers
        
        # 定义网络层
        self.layers = nn.ModuleList()
        if num_layers == 0:
            self._add_layer(self.input_dim, output_dim, use_orthogonal_init, gain, is_last=True)
        else:
            for i in range(num_layers):
                is_first = (i == 0)
                is_last = (i == num_layers - 1)
                
                in_dim = self.input_dim if is_first else hidden_dim
                out_dim = output_dim if is_last else hidden_dim
                
                # 添加线性层
                self._add_layer(in_dim, out_dim, use_orthogonal_init, gain, is_last)
                
                # 添加BN层（非最后一层且启用BN）
                if use_bn and not is_last:
                    self.layers.append(nn.BatchNorm1d(out_dim))

    def _add_layer(self, in_dim, out_dim, use_orthog, gain, is_last=False):
        """添加网络层并初始化"""
        layer = nn.Linear(in_dim, out_dim)
        if use_orthog:
            orthogonal_init(layer, gain=gain)
        self.layers.append(layer)
        
        # 最后一层不添加激活函数
        if not is_last and self.hidden_activation:
            self.layers.append(self.hidden_activation())

    def forward(self, x):
        # 处理嵌入特征
        if self.emb_proj is not None:
            orig_emb_dim = self.embedding_dims[0]
            # 分割特征
            base_feat = x[:, :-orig_emb_dim]
            emb_feat = x[:, -orig_emb_dim:]
            # 投影嵌入
            proj_emb = self.emb_proj(emb_feat)
            # 合并特征
            x = torch.cat([base_feat, proj_emb], dim=1)

        # 前向传播
        residual = None
        for i, layer in enumerate(self.layers):
            # 处理残差连接
            if isinstance(layer, nn.Linear) and residual is not None:
                new_x = layer(x)
                # 维度匹配时添加残差
                if new_x.shape == residual.shape:
                    x = new_x + residual
                else:
                    x = new_x
                residual = x  # 更新残差
            else:
                x = layer(x)
                
                # BN层后不更新残量
                if not isinstance(layer, nn.BatchNorm1d):
                    residual = x

        return x.squeeze()


def calculate_log_pi(log_stds, noises, actions):
    gaussian_log_probs = torch.sum((-0.5 * torch.pow(noises,2) - log_stds),
        dim=-1, keepdim=True) - 0.5 * math.log(2 * math.pi) * log_stds.size(-1)

    return gaussian_log_probs - torch.log(
        1 - actions.pow(2) + 1e-6).sum(dim=-1, keepdim=True)


def reparameterize(means, log_stds):
    noises = torch.randn_like(means)
    us = means + noises * torch.exp(log_stds)
    actions = torch.tanh(us)
    return actions, calculate_log_pi(log_stds, noises, actions)


def atanh(x):
    return 0.5 * (torch.log(1 + x + 1e-6) - torch.log(1 - x + 1e-6))


def evaluate_lop_pi(means, log_stds, actions):
    noises = (atanh(actions) - means) / (torch.exp(log_stds) + 1e-8)
    return calculate_log_pi(log_stds, noises, actions)
