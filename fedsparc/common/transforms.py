import torchvision.transforms as T
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

def eval_tf(size=224): return T.Compose([T.Resize(int(size * 1.14)), T.CenterCrop(size), T.ToTensor(), T.Normalize(MEAN, STD)])
def train_tf(size=224): return T.Compose([T.RandomResizedCrop(size, scale=(0.6, 1.0)), T.RandomHorizontalFlip(), T.ColorJitter(0.2, 0.2, 0.2), T.ToTensor(), T.Normalize(MEAN, STD)])
def weak_tf(size=224): return T.Compose([T.RandomResizedCrop(size, scale=(0.8, 1.0)), T.RandomHorizontalFlip(), T.ToTensor(), T.Normalize(MEAN, STD)])
def strong_tf(size=224): return T.Compose([T.RandomResizedCrop(size, scale=(0.5, 1.0)), T.RandomHorizontalFlip(), T.RandAugment(2, 9), T.ToTensor(), T.Normalize(MEAN, STD)])

class TwoViews:
    """Returns (weak, strong) views of one PIL image for weak-strong consistency."""
    def __init__(self, size=224): self.w, self.s = weak_tf(size), strong_tf(size)
    def __call__(self, img): return self.w(img), self.s(img)
