# Coding Practices

## OOP, Modules and Layers

- Object Oriented Programming
  - Encapsulation: Hiding data implementation by restricting access to public methods.
  - Data Abstraction: A concept or an idea which is not associated with any particular instance.
  - Inheritance: Allows derived classes to reuse the code of existing super classes.
  - Polymorphism: Code that works on the superclass works on any subclass, but behavior depends on subclass.
```
class ActivationFunction(nn.Module):
    def __init__(self):
        super().__init__()
        self.name = self.__class__.__name__
        self.config = {"name": self.name}

class Sigmoid(ActivationFunction):
    def forward(self, x):
        return 1/(1+torch.exp(-x))

class Tanh(ActivationFunction):
    def forward(self, x):
        x_exp, neg_x_exp = torch.exp(x), torch.exp(-x)
        return (x_exp - neg_x_exp) / (x_exp + neg_x_exp)
```
- Modules and Layers
  - In PyTorch/FLAX, we use the concept of a module
  - Modules have an `__init__` method to initialize variables, a `forward` method to describe how inputs turn into outputs, and other [useful implemented methods](https://pytorch.org/docs/stable/generated/torch.nn.Module.html). 
  - Individual layers, multiple layers and even multiple modules can comprise a module. 

## Python

  - Iterators and generators
    - An iterator is any object with `__iter__()` and `__next__()` methods
      - The first returns the object itself and is used in `for` and `in` statements
      - The second returns the next value in the iteration
    - A generator is a function that returns an iterator. It is an easy way to create iterators. 
    - Every generator is an iterator, but the converse is not true.
    - An iterator can be a full class that offers additional functionality.
  - Decorators
    - Functions are first class objects in Python - they can be passed as arguments to other functions and return by functions. 
```
def time_function(f):
    def wrapper(*args, **kwargs):
        begin = time.time()
        result = f(*args, **kwargs)
        end = time.time()
        print(end - begin)
        return result
    return wrapper
    
@time_function
def f1():
    print("f1")
    
@time_function
def f2(a, b):
    print(f"{a}, {b}")
```
    - The decorator is applied once, when `def` executes: `f1 = time_function(f1)`. The decorator never sees call-site arguments — a later call `f2(3, 4)` invokes the returned `wrapper(3, 4)`, which forwards the arguments to the original `f2`.
    - Note the decorator must *return a wrapper function*; a version that calls `f()` immediately and returns its result would run the function at definition time and rebind the name to the result.
    - Common decorators
      - Python
        - `@classmethod`
          - Bound to a particular class and not tied to any instances
          - Function takes in `cls` as argument
        - `@abstractmethod`
          - Declared in a class without a method definition
          - Subclasses must implement _all_ abstract methods
        - `@staticmethod`
          - Bound to a class and _not_ the object of the class
            - Hence, it does not take in `self` as an argument, and you do not instantiate an object when you want to call this function
          - Often used for utility functions that don't depend on the class or the instance of the class
          - Why define it in the class then? Organizational purposes. 
          - Why is the decorator needed? So that an object of the class can call the method.
        - `@property`
          - Defines getters and setters
          - Why not just use attributes?
            - This gives us more control over the getting and setting process, while keeping backward compatibility
```
class Geek:
    def __init__(self):
        self._name = 0

    @property
    def name(self):
      print("Getter Called")
      return self._name

    @name.setter
    def name(self, name):
      print("Setter called")
      self._name = name
```
- Python (continued)
  - Decorators in DL
    - `@torch.no_grad`: runs the function without tracking gradients
  - `*args` and `**kwargs`
    - They pass in a variable number of arguments
    - You can call `foo(1, 2, 3, 4, num1 = 5, num2 = 6)` for a function defined as `foo(a, b, *args, **kwargs)`
  - Default arguments
    - Default arguments are evaluated once when the module is loaded, and are shared across all callers.
    - Mutable default arguments would be passed from function call to function call.
    - If we don't want this behavior, we should have mutable arguments have `None` as their default value.
  - PEP
    - `_var`: Hint that this variable is intended for internal use
    - `__var`: Name mangling - it makes it harder to amend the attribute `var`, although it still is possible
    - `var_`: Break naming conflict if `var` is already a keyword
    - `__var__`: Dunder methods, reserved for special use
    - `_`: Insignificant variable
  - Misc
    - 2d array initialization: `[[0]*cols for _ in range(rows)]`
    - `functools.partial(f, x)`: a new function with `f`'s first argument fixed to `x`

## DL File Organization
- I typically see some version of the following organization
  - model
    - model code
    - layers/blocks
    - processing code (e.g tokenizers)
  - data
  - notebooks/experiments
  - tests

## Misc
- DL
  - At the last layer, we often return logits and leave it to the loss functions to normalize them for us.

