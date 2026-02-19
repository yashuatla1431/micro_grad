
import math
class Value:
    def __init__(self,data,_children=(),_op='',label='',grad=0.0):
        self.data = data
        self._prev = set(_children)
        self._op = _op
        self.label = label
        self.grad = grad
        self._backwards = lambda: None
    
    def __add__(self,other):
        value = self.data + other.data
        out = Value(value,(self,other),'+')
        def _backwards():
            self.grad += out.grad
            other.grad += out.grad
        out._backwards = _backwards
        return out
    
    def __mul__(self,other):
        value = self.data * other.data
        out = Value(value,(self,other),'*')
        def _backwards():
            self.grad += out.grad*other.data
            other.grad += out.grad*self.data
        out._backwards = _backwards
        return out
    
    def __sub__(self,other):
        value = self.data - other.data
        out = Value(value,(self,other),'-')
        def _backwards():
            self.grad += out.grad
            other.grad += -out.grad
        out._backwards = _backwards
        return out
    
    def tanh(self):
        value = (math.exp(2*self.data)-1)/(math.exp(2*self.data)+1)
        out = Value(value,(self,),'tanh')
        def _backwards():
            self.grad += out.grad*(1 - value**2)
        out._backwards = _backwards
        return out
    
    def backwards(self):
        self.grad = 1.0
        visited = set()
        topo = []
        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for node in v._prev:
                    build_topo(node)
                topo.append(v)
        build_topo(self)
        for node in reversed(topo):
            node._backwards()

    def __repr__(self):
        return f"Value({self.data},{self.label})"


from graphviz import Digraph

def trace(root):
  # builds a set of all nodes and edges in a graph
  nodes, edges = set(), set()
  def build(v):
    if v not in nodes:
      nodes.add(v)
      for child in v._prev:
        edges.add((child, v))
        build(child)
  build(root)
  return nodes, edges

def draw_dot(root):
  dot = Digraph(format='svg', graph_attr={'rankdir': 'LR'}) # LR = left to right
  
  nodes, edges = trace(root)
  for n in nodes:
    uid = str(id(n))
    # for any value in the graph, create a rectangular ('record') node for it
    dot.node(name = uid, label = "{ %s | data %.4f | grad %.4f }" % (n.label, n.data, n.grad), shape='record')
    if n._op:
      # if this value is a result of some operation, create an op node for it
      dot.node(name = uid + n._op, label = n._op)
      # and connect this node to it
      dot.edge(uid + n._op, uid)

  for n1, n2 in edges:
    # connect n1 to the op node of n2
    dot.edge(str(id(n1)), str(id(n2)) + n2._op)

  return dot


a = Value(2.0,label='a')
b = Value(-3.0,label='b')
c = Value(10.0,label='c')
e = a * b ; e.label = 'e'
d = c + e ; d.label = 'd'
f = Value(-2.0,label='f') 
L = d * f ; L.label = 'L'
draw_dot(L)


# manual_grad 
f.grad = 4.0
d.grad = -2.0
c.grad = -2.0
e.grad = -2.0
a.grad = 6.0
b.grad = -4.0
L.grad = 1.0
draw_dot(L)


L.backwards()
draw_dot(L)





