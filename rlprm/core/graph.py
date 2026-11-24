import numpy as np
import networkx as nx

class Graph(object):

    def __init__(self, node_data, link_data):
        G = nx.DiGraph()
        # 添加节点和节点属性（包括坐标）
        
        for index, row in node_data.iterrows():
            node_attributes = row.to_dict()
            # 删除 'id' 属性，因为它应该是节点的标识符
            node_attributes.pop('node_id')
            G.add_node(row['node_id'], **node_attributes)

        # 添加边和边属性（包括长度）
        for index, row in link_data.iterrows():
            # 将行中的所有列作为属性添加到边
            edge_attributes = row.to_dict()
            # 删除 'source' 和 'target' 属性，因为它们定义了边的连接
            edge_attributes.pop('from_')
            edge_attributes.pop('to_')
            G.add_edge(row['from_'], row['to_'], **edge_attributes)

        edges = []
        for u1, v1 in G.edges:
            for u2, v2 in G.edges:
                if v1 == u2:
                    link_id1 = int(G.edges[u1, v1]['link_id'])
                    link_id2 = int(G.edges[u2, v2]['link_id'])

                    edges.append([link_id1,link_id2])
        self.node_data = node_data
        self.link_data = link_data
        self.links = link_data.index.values
        self.edges = np.array(edges)
        self.senders = self.edges[:,0]
        self.receivers = self.edges[:,1]