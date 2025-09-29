def hello_world(name: str): # Specify type hint
    print(f"Hello, {name}!")

def hello_john(name: str = "John"): # Specify type hint with default value
    print(f"Hello, {name}!")

def hello_optional(print_output: bool, name: str = "John"): # Must put default/optional arguments at the end
    if print_output:
        print(f"Hello, {name}!")

def hello_return(name: str = "John") -> str: # Specify the typing of the returned object with an arrow ->
    return f"Hello, {name}!"

def hello_with_description(name: str = "John") -> str:
    """
    Returns a string welcoming the individual whose name is provided.

    args:
        - name : Individual's name

    returns:
        - hello : String with hello, name.

    """
    return f"Hello, {name}!"


class Test():
    def __init__(self):
        pass

    def run(self):
        print("Do something...")


dict = {
    "John": 29,
    "Troy": 27,
}

defaultdict[list] = {
    ("Troy", 29): "123 Test St",
    ("Troy", 27): "456 Example St",
}

list = [1, 2, 3, 4, 5, 6]
list.append(7)
list2 = [4, 5, 6, 7, 8, 9]

a, b = zip(list, list2)
a1, b1 = 1, 4
a2, b2 = 2, 5



tuple = [("Donor_index", 1), ("Donor_resname", "OCT"), ...]

array = [1, 2, 3, 4, 5]

array2 = array[i:e:s] # <- i is the first index (inclusive), e is the final index (exclusive; domain does not include e), s is the number to skip between samples
                      # if you leave i, e, s to be empty, then it assumes "first element", "last element", "include every element" by default