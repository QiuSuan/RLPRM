import torch
import torch.nn.init as init
from .Model_utils import build_mlp, build_resmlp
from .LBFGS import LBFGS
import numpy as np
import matplotlib.pyplot as plt
import copy


class UERL(object):  # utility editing recursive logit
    def __init__(
        self,
        graph,
        features,
        betas,
        embedding_detail=None,
        mu=1.0,
        init_bias=-5,
        init_param=None,
        network_detail=None,
        is_ue=True,
        ue_type="feasible",
        ue_radius=1,
        optimizer="LBFGS",
        epochs=100,
        lr=1,
        tolerance_change=1e-100,
        loss_cal_way="2",
        is_mean=1,
        is_print=1,
        print_epochs=1,
        device=None,
    ):
        if network_detail is None:
            network_detail = {
                "type": "mlp",
                "hidden_dim": 64,
                "num_layers": 0,
                "hidden_activation": None,
                "output_activation": None,
                "use_orthogonal_init": False,
                "gain": False,
            }
        if embedding_detail is None:
            embedding_detail = {
                "embedding": None,
                "embedding_k": True,
                "embedding_a": True,
                "embedding_dim": 8,
            }
        self.graph = graph
        if device is not None:
            self.device = device
        else:
            self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        x_edge = ()
        self.fixed_v = np.zeros(len(graph.edges), dtype=float)
        for var_name, init_val, to_estimate in betas:
            if to_estimate == 0:
                f, var_type = features[var_name]
                x_edge += (f,)
            else:
                f, var_type = features[var_name]
                if var_type == "edge":
                    self.fixed_v += init_val * f

        self.embedding = None
        self.embedding_detail = embedding_detail
        if self.embedding_detail["embedding"] is not None:
            # 按g.links的fid顺序提取embedding
            ordered_fids = [link["fid"] for _, link in graph.link_data.iterrows()]
            self.embedding = torch.tensor(
                [embedding_detail["embedding"][str(fid)] for fid in ordered_fids],
                dtype=torch.float64,
            ).to(self.device)

        self.embedding_dim = (
            None
            if self.embedding_detail["embedding"] == None
            else (self.embedding.shape[1], embedding_detail["embedding_dim"])
        )

        self.loss_cal_way = loss_cal_way
        self.is_mean = is_mean
        self.is_print = is_print
        self.print_epochs = print_epochs

        self.x_edge = torch.from_numpy(np.stack(x_edge, axis=1)).to(
            device=self.device, dtype=torch.float64
        )
        # 拼接embedding特征
        if self.embedding_detail["embedding"] is not None:
            if self.embedding_detail["embedding_k"]:
                self.x_edge = torch.cat(
                    [self.x_edge, self.embedding[self.graph.senders]], 1
                )
            if self.embedding_detail["embedding_a"]:
                self.x_edge = torch.cat(
                    [self.x_edge, self.embedding[self.graph.receivers]], 1
                )
            self.embedding_dim = (
                self.embedding.shape[1]
                * (
                    self.embedding_detail["embedding_k"]
                    + self.embedding_detail["embedding_a"]
                ),
                embedding_detail["embedding_dim"],
            )
        else:
            self.embedding_dim = None
        self.fixed_v = torch.from_numpy(self.fixed_v).to(self.device)

        if network_detail["type"] == "mlp":
            hidden_dim = network_detail["hidden_dim"]
            num_layers = network_detail["num_layers"]
            hidden_activation = network_detail["hidden_activation"]
            output_activation = network_detail["output_activation"]
            use_orthogonal_init = network_detail["use_orthogonal_init"]
            gain = network_detail["gain"]
            self.model = build_mlp(
                self.x_edge.shape[1],
                1,
                self.embedding_dim,
                hidden_dim,
                num_layers,
                hidden_activation,
                output_activation,
                use_orthogonal_init,
                gain,
            ).to(device=self.device, dtype=torch.float64)
        elif network_detail["type"] == "resmlp":
            hidden_dim = network_detail["hidden_dim"]
            num_layers = network_detail["num_layers"]
            hidden_activation = network_detail["hidden_activation"]
            output_activation = network_detail["output_activation"]
            use_orthogonal_init = network_detail["use_orthogonal_init"]
            gain = network_detail["gain"]
            self.model = build_resmlp(
                self.x_edge.shape[1],
                1,
                self.embedding_dim,
                hidden_dim,
                num_layers,
                hidden_activation,
                output_activation,
                use_orthogonal_init,
                gain,
            ).to(device=self.device, dtype=torch.float64)

        if init_param is not None:
            init_param = torch.tensor(init_param, dtype=torch.float64)
            self.model.layers[-1].weight.data = init_param[:-1].unsqueeze(0)
            self.model.layers[-1].bias.data = init_param[-1]
        else:
            init.constant_(self.model.layers[-1].weight, 0.0)
            init.constant_(self.model.layers[-1].bias, init_bias)

        self.mu = mu
        self.optimizer = optimizer
        self.epochs = epochs
        self.lr = lr
        self.tolerance_change = tolerance_change
        self.is_ue = is_ue
        self.ue_type = ue_type
        self.ue_radius = ue_radius
        self.print_condition = False
        self.print_numerical = False

    def _eval_v(self):
        # weight vector of size L x 1
        self.v_edge = self.model(self.x_edge) + self.fixed_v

    def _eval_exp_v(self):
        self._eval_v()
        self.exp_v_edge = torch.exp(self.mu * self.v_edge)

    def _eval_M(self):
        self._eval_exp_v()
        L = len(self.graph.links)
        # 更高效地构造稀疏索引：先组合为一个 numpy.ndarray，再一次性转为 tensor
        indices_np = np.vstack([self.graph.senders, self.graph.receivers])
        indices = torch.tensor(indices_np, dtype=torch.long, device=self.device)
        values = self.exp_v_edge.to(self.device)
        M = torch.sparse_coo_tensor(
            indices, values, size=(L, L), requires_grad=True
        ).to(self.device)
        return M

    def _eval_prob_ds(self, d_s, save_p=False):
        # input
        self._eval_exp_v()
        L = len(self.graph.links)

        # update v by dummy edges
        edges_dummy = [(d, L) for d in d_s]
        edges_dummy = np.array(edges_dummy)

        # 主矩阵 M（含 dummy），同样避免 list-of-ndarrays 的低效构造
        indices_main_np = np.vstack([self.graph.senders, self.graph.receivers])
        indices_main = torch.tensor(
            indices_main_np, dtype=torch.long, device=self.device
        )
        values_main = self.exp_v_edge.to(self.device)
        M = torch.sparse_coo_tensor(
            indices_main, values_main, size=(L + 1, L + 1), requires_grad=True
        ).to(self.device)

        if self.loss_cal_way == "2":
            # 构造带 dummy 的单位基矩阵 One_Base_L
            row_idx = np.append(edges_dummy[:, 0], [L])
            col_idx = np.append(edges_dummy[:, 1], [L])
            indices_one_np = np.vstack([row_idx, col_idx])
            indices_one = torch.tensor(
                indices_one_np, dtype=torch.long, device=self.device
            )
            values_one = torch.ones(
                edges_dummy.shape[0] + 1, dtype=torch.float64, device=self.device
            )
            One_Base_L = torch.sparse_coo_tensor(
                indices_one, values_one, size=(L + 1, L + 1)
            ).to(self.device)
            self.M_ds = (M + One_Base_L).to_dense()
        b = torch.zeros((L + 1, len(d_s)), dtype=torch.float64).to(self.device)  # S x 1
        b[d_s, torch.arange(len(d_s))] = 1.0
        b[L, :] = 1.0
        # compute z
        # 单位矩阵 I 的高效稀疏构造
        eye_idx = np.arange(L + 1)
        indices_eye_np = np.vstack([eye_idx, eye_idx])
        indices_eye = torch.tensor(indices_eye_np, dtype=torch.long, device=self.device)
        values_eye = torch.ones(L + 1, dtype=torch.float64, device=self.device)
        I = torch.sparse_coo_tensor(
            indices_eye, values_eye, size=(L + 1, L + 1), requires_grad=True
        ).to(self.device)
        self.z = torch.linalg.solve((I - M).to_dense(), b)

        if (self.z < 0).any():
            # if save_p:
            #     print('self.z存在<=0的元素')
            if self.is_print:
                if self.get_spectral_radius() >= 1 and self.print_condition == False:
                    print("充要条件约束起到作用", self.get_spectral_radius())
                    self.print_condition = True
                    return 0
                if self.print_numerical == False:
                    print("数值线搜索起到作用")
                    self.print_numerical = True
                # print('z',z)
                # print('z should be meaningful')

        # compute the probility
        if self.loss_cal_way == "1" or save_p:
            for d in d_s:
                p_pair = self.exp_v_edge * (
                    self.z[self.graph.receivers, d_s.index(d)]
                    / self.z[self.graph.senders, d_s.index(d)]
                )
                p_pair[torch.isnan(p_pair)] = 0.0
                p_pair = torch.cat(
                    [p_pair, torch.ones(2, dtype=torch.float64).to(self.device)]
                )

                row_idx = np.append(self.graph.senders, [d, L])
                col_idx = np.append(self.graph.receivers, [L, L])
                indices_p_np = np.vstack([row_idx, col_idx])
                indices_p = torch.tensor(
                    indices_p_np, dtype=torch.long, device=self.device
                )
                values_p = p_pair.to(self.device)

                p = torch.sparse_coo_tensor(
                    indices_p, values_p, size=(L + 1, L + 1), requires_grad=True
                ).to(self.device)  # S x S

                p = p.to_dense()
                # The physical destination terminates the route; dummy pads it.
                # Do not retain real outgoing transitions after reaching d.
                p[d, :] = 0.0
                p[d, L] = 1.0
                self.p[d] = p
        return 1

    def _eval_p(self, ods=None, observations=None, save_p=False):
        if observations is None:
            observations = {}
        if ods is None:
            ods = {}
        self.p = {}
        merged_ods = set(ods) | set(observations.keys())
        self.d_s = tuple(set([od[1] for od in merged_ods]))
        result = self._eval_prob_ds(self.d_s, save_p=save_p)
        if result == 0:
            return 0
        return 1

    def calc_likelihood(self, observations):
        # obtain probability with model
        result = self._eval_p(observations=observations)
        if result == 0:
            return 0

        # calculate log-likelihood
        LogLikelihood = 0.0
        for od, paths in observations.items():
            max_len, _ = paths.shape

            if self.loss_cal_way == "1":
                p = self.p[od[1]]
                for j in range(max_len - 1):
                    Likelihood = p[paths[j], paths[j + 1]]
                    if not (Likelihood > 0.0).all():
                        return 0
                    if self.is_mean:
                        LogLikelihood = LogLikelihood + torch.mean(
                            torch.log(Likelihood)
                        )
                    else:
                        LogLikelihood = LogLikelihood + torch.sum(torch.log(Likelihood))
            elif self.loss_cal_way == "2":
                o, d = od
                for j in range(max_len - 1):
                    Likelihood = self.M_ds[paths[j], paths[j + 1]]
                    if self.is_mean:
                        LogLikelihood = LogLikelihood + torch.mean(
                            torch.log(Likelihood)
                        )
                    else:
                        LogLikelihood = LogLikelihood + torch.sum(torch.log(Likelihood))
                if self.is_mean:
                    LogLikelihood = LogLikelihood - torch.log(
                        self.z[o, self.d_s.index(d)]
                    )
                else:
                    LogLikelihood = LogLikelihood - paths.shape[1] * torch.log(
                        self.z[o, self.d_s.index(d)]
                    )
        return -LogLikelihood

    def get_spectral_radius(self):
        M = self._eval_M()
        if torch.isnan(M).any() or torch.isinf(M).any():
            return torch.tensor([1.1])
        M = M.to_dense()
        eigenvalues = torch.linalg.eigvals(M)
        return torch.max(eigenvalues.abs())

    def get_row_sum(self):
        M = self._eval_M()
        M = M.to_dense()
        return torch.sum(M, dim=1)

    def estimate(self, obs_all, obs_train, obs_val=None):
        if obs_val is None:
            obs_val = {}
        self.train_epoch_losses = []
        self.val_epoch_losses = []
        self.best_train_loss = np.inf
        self.best_train_model = None
        self.best_val_loss = np.inf
        self.best_val_model = None
        if self.optimizer == "LBFGS":
            optimizer = LBFGS(
                [{"params": self.model.parameters()}],
                lr=self.lr,
                max_iter=self.epochs,
                tolerance_change=self.tolerance_change,
            )
            self.inner_epoch = 0  # 维护一个内部 epoch 计数器

            def numerical_feasibility_closure():
                with torch.no_grad():
                    available = self.calc_likelihood(obs_all)
                return available

            if self.is_ue:
                if self.ue_type == "feasible":

                    def spectral_radius_closure():
                        spectral_radius = self.get_spectral_radius()
                        return spectral_radius < self.ue_radius

                    radius_closure = spectral_radius_closure
                    self.get_radius = self.get_spectral_radius
                elif self.ue_type == "strict":

                    def row_sum_closure():
                        row_sums = self.get_row_sum()
                        row_sum = torch.max(row_sums)
                        return row_sum < self.ue_radius

                    radius_closure = row_sum_closure
                    self.get_radius = self.get_row_sum

                def closure():
                    # negative log-likelihood function
                    loss = self.calc_likelihood(obs_train)

                    if loss.item() < self.best_train_loss:
                        self.best_train_loss = loss.item()
                        self.best_train_model = copy.deepcopy(self.model)
                    if (
                        self.inner_epoch >= len(self.train_epoch_losses)
                        and torch.isnan(loss) == False
                        and torch.isinf(loss) == False
                    ):
                        self.train_epoch_losses.append(loss.item())
                        if self.inner_epoch % self.print_epochs == 0:
                            print("iteration:", self.inner_epoch, "Train_LL", loss)

                    if len(obs_val):
                        with torch.no_grad():
                            loss_val = self.calc_likelihood(obs_val)

                        if loss_val.item() < self.best_val_loss:
                            self.best_val_loss = loss_val.item()
                            self.best_val_model = copy.deepcopy(self.model)
                        if (
                            self.inner_epoch >= len(self.val_epoch_losses)
                            and torch.isnan(loss_val) == False
                            and torch.isinf(loss_val) == False
                        ):
                            self.val_epoch_losses.append(loss_val.item())
                            if self.inner_epoch % self.print_epochs == 0:
                                print(
                                    "iteration:", self.inner_epoch, "Val_LL", loss_val
                                )

                    optimizer.zero_grad()
                    loss.backward()
                    self.inner_epoch += 1
                    return loss

                optimizer.step(
                    closure=closure,
                    check_closures=[radius_closure, numerical_feasibility_closure],
                )
            else:

                def closure():
                    # self.p = {}; self.z = {}
                    # if self.loss_cal_way == '2':
                    #     self.M_ds = None
                    # negative log-likelihood function
                    loss = self.calc_likelihood(obs_train)

                    if loss.item() < self.best_train_loss:
                        self.best_train_loss = loss.item()
                        self.best_train_model = copy.deepcopy(self.model)
                    if (
                        self.inner_epoch >= len(self.train_epoch_losses)
                        and torch.isnan(loss) == False
                        and torch.isinf(loss) == False
                    ):
                        self.train_epoch_losses.append(loss.item())
                        if self.inner_epoch % self.print_epochs == 0:
                            print("iteration:", self.inner_epoch, "Train_LL", loss)

                    if len(obs_val):
                        with torch.no_grad():
                            loss_val = self.calc_likelihood(obs_val)

                        if loss_val.item() < self.best_val_loss:
                            self.best_val_loss = loss_val.item()
                            self.best_val_model = copy.deepcopy(self.model)
                        if (
                            self.inner_epoch >= len(self.val_epoch_losses)
                            and torch.isnan(loss_val) == False
                            and torch.isinf(loss_val) == False
                        ):
                            self.val_epoch_losses.append(loss_val.item())
                            if self.inner_epoch % self.print_epochs == 0:
                                print(
                                    "iteration:", self.inner_epoch, "Val_LL", loss_val
                                )

                    optimizer.zero_grad()
                    loss.backward()
                    self.inner_epoch += 1
                    return loss

                optimizer.step(closure=closure)

        elif self.optimizer == "Adam":
            optimizer = torch.optim.Adam(
                [{"params": self.model.parameters()}], lr=self.lr
            )

            for self.inner_epoch in range(self.epochs):
                loss = self.calc_likelihood(obs_train)
                if loss.item() < self.best_train_loss:
                    self.best_train_loss = loss.item()
                    self.best_train_model = copy.deepcopy(self.model)
                if (
                    self.inner_epoch >= len(self.train_epoch_losses)
                    and torch.isnan(loss) == False
                    and torch.isinf(loss) == False
                ):
                    self.train_epoch_losses.append(loss.item())
                    if self.inner_epoch % self.print_epochs == 0:
                        print("iteration:", self.inner_epoch, "Train_LL", loss)

                if len(obs_val):
                    with torch.no_grad():
                        loss_val = self.calc_likelihood(obs_val)

                    if loss_val.item() < self.best_val_loss:
                        self.best_val_loss = loss_val.item()
                        self.best_val_model = copy.deepcopy(self.model)
                    if (
                        self.inner_epoch >= len(self.val_epoch_losses)
                        and torch.isnan(loss_val) == False
                        and torch.isinf(loss_val) == False
                    ):
                        self.val_epoch_losses.append(loss_val.item())
                        if self.inner_epoch % self.print_epochs == 0:
                            print("iteration:", self.inner_epoch, "Val_LL", loss_val)

                optimizer.zero_grad()  # 清除梯度
                loss.backward()  # 计算梯度
                optimizer.step()  # 更新模型参数

        if len(obs_val):
            self.model = copy.deepcopy(self.best_val_model)
        else:
            self.model = copy.deepcopy(self.best_train_model)

        if self.is_print:
            print("self.best_train_loss", self.best_train_loss)
            print("self.best_val_loss", self.best_val_loss)
            plt.plot(self.train_epoch_losses, label="Train_Loss")
            plt.plot(self.val_epoch_losses, label="Val_Loss")
            plt.xlabel("Epoch")
            plt.ylabel("Loss")
            plt.title("Loss Curve")
            plt.legend()
            plt.show()

    def sample_path(self, ods, sample_size, max_len=False):
        all_seq = ()
        L = len(self.graph.links)
        with torch.no_grad():
            _ = self._eval_p(ods, save_p=True)

        for od in ods:
            o, d = od
            p = self.p[d].detach().numpy()
            # init nodes
            seq0 = [o for _ in range(sample_size)]
            # sampling
            seq = [seq0]
            while True:
                states = seq[-1]
                actions = self._random_choice(p[states])
                seq.append(actions)
                if (actions == L).all() or len(seq) == max_len:
                    break
            all_seq += (np.array(seq),)

        return all_seq

    def _random_choice(self, p_array):
        p_cumsum = np.cumsum(p_array, axis=1)
        udraws = np.random.uniform(size=p_array.shape[0])
        choices = p_array.shape[1] - np.sum(udraws[:, np.newaxis] < p_cumsum, axis=1)
        # Fix: Clamp indices to be within valid range (0 to shape[1]-1)
        return np.minimum(choices, p_array.shape[1] - 1)
