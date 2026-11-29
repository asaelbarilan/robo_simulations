"""Small environment registry; architecture/model plugins are intentionally not extracted."""
class Registry:
    def __init__(self):self.items={}
    def build(self,category,name,params):return self.items[(category,name)](**params)
REGISTRY=Registry()
def register(category,name):
    def wrap(cls):
        REGISTRY.items[(category,name)]=cls
        return cls
    return wrap
