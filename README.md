# micrograd: Because Who Needs PyTorch for Everything?

So you want to understand how neural networks *actually* work under the hood? Well, buckle up buttercup, because this is micrograd - a tiny autograd engine that fits in like 60 lines of Python and will make you feel like a wizard.

## What Even Is This?

Remember when you first learned that neural networks do backpropagation and you nodded along pretending to understand? Yeah, me too. This little beast is here to fix that.

micrograd is basically a "baby's first autograd engine" that:
- Wraps numbers in a `Value` class (fancy, I know)
- Tracks all the math operations you do to those numbers
- Magically computes gradients for you using backprop
- Makes you realize that PyTorch isn't doing black magic, just... this

It's like if PyTorch went on a diet and lost 99.99% of its features, but kept the cool part.

## What Can It Do?

Not much, but that's the point! You get:

- **Basic Math**: Addition, multiplication, subtraction (we're living in luxury here)
- **tanh activation**: Because every neural network needs at least one squiggly function
- **Automatic differentiation**: The `.backward()` method that makes gradients appear out of thin air
- **Cool visualizations**: Pretty graphs that show you the entire computation graph (courtesy of graphviz)

## How Do I Use This Thing?

It's stupidly simple:

```python
from microGrad import Value

# Create some values
a = Value(2.0, label='a')
b = Value(-3.0, label='b')
c = Value(10.0, label='c')

# Do some math (building a computation graph without even knowing it)
e = a * b
e.label = 'e'
d = c + e
d.label = 'd'
f = Value(-2.0, label='f')
L = d * f
L.label = 'L'

# BOOM - compute all the gradients
L.backward()

# Check out the gradients
print(f"a.grad = {a.grad}")  # How much does 'L' care about 'a'?
print(f"b.grad = {b.grad}")  # Spoiler: it cares
```

Want to see what's happening? Just visualize it:

```python
from microGrad import draw_dot

draw_dot(L)  # Prepare to have your mind blown by boxes and arrows
```

## Why Should I Care?

Because understanding this is like understanding the engine of a car before you drive it. Sure, you can use PyTorch without knowing how autograd works, just like you can drive without knowing what a crankshaft does. But where's the fun in that?

Plus:
- You'll actually understand what "computational graph" means
- Backpropagation will stop being scary math wizardry
- You can flex at parties (okay, maybe just ML study groups)
- It's only ~60 lines of code. You've probably written longer email responses.

## The Secret Sauce

The magic is in the `._backward()` functions that get attached to each operation. When you call `.backward()`:

1. It topologically sorts all the values in your computation graph (because math has an order, who knew?)
2. Walks backward through the graph
3. Each node propagates gradients to its children using the chain rule
4. Your gradients appear, and you feel like a wizard

## What's Missing?

Oh boy, where do I start:
- No tensors (just scalars, baby)
- No GPU support (your M1 chip is crying)
- No optimizers (you'll have to update weights yourself like a caveman)
- No loss functions (besides whatever you cook up)
- No ReLU (we're team tanh here)
- No division operator (just multiply by the reciprocal, nerd)

But honestly? That's the beauty of it. It's stripped down to the absolute core concept.

## Requirements

```
python 3.x
graphviz (for the pretty pictures)
math (comes free with Python, what a steal)
```

Install graphviz:
```bash
pip install graphviz
```

## Inspiration

This is heavily inspired by [Andrej Karpathy's micrograd](https://github.com/karpathy/micrograd). If you want to learn more, check out his amazing [Neural Networks: Zero to Hero](https://www.youtube.com/watch?v=VMj-3S1tku0) series on YouTube. The man is a legend.

## Final Thoughts

If you've made it this far, just run the code. Seriously. Play with it. Break it. Build a tiny neural network with it. Watch the gradients flow. Then go back to PyTorch with a newfound appreciation for what's happening under the hood.

And remember: every massive neural network is just a bunch of these tiny operations, repeated millions of times. You've got this.

Now go forth and backpropagate!
