class BaseTransform:
    def __init__(self, online_mode=False):
        """Select offline or online processing."""
        self.online_mode = online_mode
    
    def transform(self, input):
        """Require subclasses to implement offline processing."""
        raise NotImplementedError

    def transform_online(self, input):
        """Require subclasses to implement online processing."""
        raise NotImplementedError
    
    def __call__(self, *args, **kwargs):
        """Dispatch the input to the selected processing mode."""
        if self.online_mode:
            return self.transform_online(*args, **kwargs)
        return self.transform(*args, **kwargs)
