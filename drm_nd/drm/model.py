"""Fully connected network  R^d -> R  (tanh hidden layers, linear output), as in the 3D codes."""
import torch


class MLP(torch.nn.Module):
    def __init__(self, d, width=50, depth=4):
        """depth = number of hidden layers (depth=4, width=50, d=3 gives 3 -> 50 -> 50 -> 50 -> 50 -> 1)."""
        super().__init__()
        sizes = [d] + [width] * depth
        self.hidden = torch.nn.ModuleList(torch.nn.Linear(a, b) for a, b in zip(sizes[:-1], sizes[1:]))
        self.out = torch.nn.Linear(width, 1)
        for layer in list(self.hidden) + [self.out]:
            torch.nn.init.xavier_uniform_(layer.weight)
            torch.nn.init.zeros_(layer.bias)

    def forward(self, X):
        h = X
        for layer in self.hidden:
            h = torch.tanh(layer(h))
        return self.out(h)


def derivatives(net, X, create_graph=True):
    """
    v, grad v (N,d) and the full Hessian D^2 v (N,d,d) of the network at the points X (N,d).
    (The Laplacian is the trace of the Hessian; computing the full rows costs the same d
    backward passes as computing only the diagonal.)
    """
    X = X.detach().requires_grad_(True)
    v = net(X)
    g = torch.autograd.grad(v.sum(), X, create_graph=True)[0]
    rows = [torch.autograd.grad(g[:, i].sum(), X, create_graph=create_graph, retain_graph=True)[0]
            for i in range(X.shape[1])]
    H = torch.stack(rows, 1)
    if not create_graph:
        v, g, H = v.detach(), g.detach(), H.detach()
    return v, g, H


def value_and_grad(net, X, create_graph=True):
    X = X.detach().requires_grad_(True)
    v = net(X)
    g = torch.autograd.grad(v.sum(), X, create_graph=create_graph)[0]
    return v, g
