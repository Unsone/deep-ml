import torch

def gspo_objective(log_probs_new: list[list[float]], 
                   log_probs_old: list[list[float]], 
                   rewards: list[float], 
                   epsilon: float = 0.2) -> torch.Tensor:
    """
    Compute GSPO (Group Sequence Policy Optimization) clipped objective.
    
    Args:
        log_probs_new: Log probability sequences from new policy
        log_probs_old: Log probability sequences from old policy
        rewards: Reward for each sequence
        epsilon: Clipping range for importance ratios
    
    Returns:
        Average clipped objective value (torch.Tensor)
    """
    # Your code here
    rewards = torch.tensor(rewards, dtype=torch.float32)
    G = rewards.shape[0]

    mean_r = torch.mean(rewards)
    std_r = torch.std(rewards, unbiased=False)
    if std_r == 0:
        advantages = torch.zeros_like(rewards)
    else:
        advantages = (rewards - mean_r) / std_r

    J_list = []

    for i in range(G):
        log_probs_new_i = torch.tensor(log_probs_new[i], dtype=torch.float32)
        log_probs_old_i = torch.tensor(log_probs_old[i], dtype=torch.float32)
        log_probs_diff = log_probs_new_i - log_probs_old_i
        mean_diff = torch.mean(log_probs_diff)
        significance_i = torch.exp(mean_diff)
        significance_i_clipped = torch.clamp(significance_i, min=1-epsilon, max=1+epsilon)
        Advantages_i = advantages[i]
        J_i = torch.min(significance_i * Advantages_i, significance_i_clipped * Advantages_i)
        J_list.append(J_i)

    J_Tensor = torch.stack(J_list)
    return torch.mean(J_Tensor)
    pass