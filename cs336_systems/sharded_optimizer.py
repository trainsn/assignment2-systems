import torch 
import torch.distributed as dist

class ShardedOptimizer(torch.optim.Optimizer):

    def __init__(self, params, optimizer_class, **kwargs):
        self.rank = dist.get_rank()
        self.world_size = dist.get_world_size()

        self.loads = [0] * self.world_size
        self.assignments = []
        self.local_groups = []
        self.local_optimizer = None 

        super().__init__(params, dict(kwargs))

        self.local_optimizer = optimizer_class(self.local_groups, **kwargs)

        self.defaults.update(self.local_optimizer.defaults)

        for group, local in zip(
            self.param_groups, self.local_optimizer.param_groups
        ):  
            for k, v in local.items():
                if k != "params":
                    group.setdefault(k, v)
        
        self.state = self.local_optimizer.state
    
    def add_param_group(self, param_group):
        super().add_param_group(param_group)

        group = self.param_groups[-1]
        local_params = []

        for param in group["params"]:
            owner = min(
                range(self.world_size), 
                key=lambda r: self.loads[r]
            )

            self.loads[owner] += param.numel()
            self.assignments.append((param, owner))

            if owner == self.rank:
                local_params.append(param)
        
        local_group = {
            **group,
            "params": local_params,
        }
        self.local_groups.append(local_group)

        if self.local_optimizer is not None:
            self.local_optimizer.add_param_group(local_group)

    def step(self, closure=None, **kwargs):
        for group, local_group in zip(
            self.param_groups, self.local_optimizer.param_groups
        ):
            local_group.update({
                k: v for k, v in group.items() if k != "params"
            })
        
        # update local parameters only 
        loss = self.local_optimizer.step(closure, **kwargs)

        # broadcast updated parameters to all ranks
        with torch.no_grad():
            for param, owner in self.assignments:
                dist.broadcast(param, src=owner)
        
        return loss 
    
