from ...common.models import EmbedNet
STUDENT_ARCHS = ["mobilenet_v2", "mobilenet_v3_small", "resnet18", "ghostnet"]   # "MobileNet V18" in the deck -> use mobilenet_v2 (or v3_small)

def build_student(arch, d, pretrained=False, scale=16.0):
    return EmbedNet(arch, d, pretrained=pretrained, scale=scale)
