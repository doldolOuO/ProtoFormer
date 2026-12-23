class params:
    def __init__(self):
        # Training parameters
        self.batch_size = 8
        self.nThreads = 8
        self.lr = 0.0005
        self.milestones = [100, 200, 300]
        self.dataset = 'SSC-PC'  # SSC-PC or NYUCAD-PC
        self.n_epochs = 400
        self.eval_epoch = 1
        self.resume = False
        # Resuming training requires a full checkpoint.
        self.ckpt = {
            'SSC-PC': './ckpt/sscpc.pt',
            'NYUCAD-PC': './ckpt/nyucadpc.pt',
        }[self.dataset]
