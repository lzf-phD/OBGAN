import torch

def create_model(opt):
    from .pix2pixHD_model import Pix2PixHDModel, InferenceModel
    if opt.isTrain: #True
        model = Pix2PixHDModel()
    else: #test
        model = InferenceModel()
    model.initialize(opt)
    if opt.verbose:
        print("model [%s] was created" % (model.name()))

    if opt.isTrain and len(opt.gpu_ids) and not opt.fp16:
        model = torch.nn.DataParallel(model, device_ids=opt.gpu_ids)

    return model
