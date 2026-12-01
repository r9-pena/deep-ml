from typing import Tuple

def early_stopping(val_losses: list[float], patience: int, min_delta: float) -> Tuple[int, int]:
    # Your code here
    counter = 0
    best_idx = 0
    best_epoch = val_losses[best_idx]
    size = len(val_losses)
    for i in range(1,size):
        dL = best_epoch-val_losses[i]
        # if val_losses[i] < best_epoch:
        if dL > min_delta:
            best_idx = i
            best_epoch = val_losses[best_idx]
            counter=0
        else: counter +=1
        if counter >= patience:
            return i,best_idx
    
    return size-1,best_idx