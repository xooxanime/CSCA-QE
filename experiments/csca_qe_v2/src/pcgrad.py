"""
PCGrad (Projecting Conflicting Gradients) implementation for PyTorch.
Paper: "Gradient Surgery for Multi-Task Learning" (Yu et al., NeurIPS 2020).

Resolves gradient conflict between sentence regression and token error classification.
"""
import torch
import copy
import random

def project_conflicting_gradients(task_losses: list, shared_params: list):
    """
    Given a list of scalar task losses and shared model parameters,
    computes task gradients, projects conflicting gradients (where dot product < 0),
    and applies the combined non-conflicting gradient into param.grad.
    """
    # Filter shared params that require grad
    params = [p for p in shared_params if p.requires_grad]
    if not params:
        return

    # 1. Compute per-task gradients
    task_grads = []
    for loss in task_losses:
        if loss is None or not loss.requires_grad or loss.item() == 0.0:
            continue
        grads = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
        # Flatten into a single 1D vector
        flat_grad = []
        for g, p in zip(grads, params):
            if g is not None:
                flat_grad.append(g.contiguous().view(-1))
            else:
                flat_grad.append(torch.zeros_like(p).contiguous().view(-1))
        task_grads.append(torch.cat(flat_grad))

    if not task_grads:
        return

    num_tasks = len(task_grads)
    if num_tasks == 1:
        # Single task, just set grad directly
        single_g = task_grads[0]
        offset = 0
        for p in params:
            numel = p.numel()
            p.grad = single_g[offset:offset + numel].view_as(p).clone()
            offset += numel
        return

    # 2. Project conflicting gradients
    projected_grads = copy.deepcopy(task_grads)
    task_order = list(range(num_tasks))
    random.shuffle(task_order)

    for i in task_order:
        for j in task_order:
            if i == j:
                continue
            dot = torch.dot(projected_grads[i], task_grads[j])
            if dot < 0.0:
                # Conflicting gradient: project g_i onto orthogonal plane of g_j
                g_j_norm_sq = torch.dot(task_grads[j], task_grads[j]).clamp(min=1e-8)
                projected_grads[i] -= (dot / g_j_norm_sq) * task_grads[j]

    # 3. Sum projected gradients across tasks
    final_grad = torch.stack(projected_grads).sum(dim=0)

    # 4. Assign back to parameters
    offset = 0
    for p in params:
        numel = p.numel()
        g_slice = final_grad[offset:offset + numel].view_as(p)
        if p.grad is None:
            p.grad = g_slice.clone()
        else:
            p.grad.copy_(g_slice)
        offset += numel
