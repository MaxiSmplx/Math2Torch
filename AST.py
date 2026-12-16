from random import choice, random
from warnings import deprecated

class AbstractSyntaxTree():
    def __init__(self, p_leaf: float = 0.2):
        assert 0 <= p_leaf <= 1 

        self.p_leaf = p_leaf
        self.variables = ("x", "y")
        self.operators = ("add", "sub", "mul", "div")
    

    def generate_expression(self, max_depth: int):
        if max_depth <= 0 or random() < self.p_leaf:
            return choice(self.variables)
        
        operator = choice(self.operators)
        left = self.generate_expression(max_depth-1)
        right = self.generate_expression(max_depth-1)

        return (operator, left, right)


    def to_latex(self, expression): 
        if expression in self.variables:
            return expression

        operator, left, right = expression

        if operator == "add":
            return f"({self.to_latex(left)} + {self.to_latex(right)})"
        
        elif operator == "sub":
            return f"({self.to_latex(left)} - {self.to_latex(right)})"

        elif operator == "mul":
            return rf"({self.to_latex(left)} \cdot {self.to_latex(right)})"
        
        elif operator == "div":
            return rf"\frac{{{self.to_latex(left)}}}{{{self.to_latex(right)}}}"

    
    def to_torch(self, expression):
        if expression in self.variables:
            return expression
        
        operator, left, right = expression

        if operator == "add":
            return f"({self.to_torch(left)} + {self.to_torch(right)})"
        
        elif operator == "sub":
            return f"({self.to_torch(left)} - {self.to_torch(right)})"

        elif operator == "mul":
            return rf"({self.to_torch(left)} * {self.to_torch(right)})"
        
        elif operator == "div":
            return rf"({self.to_torch(left)} / {self.to_torch(right)})"

    @deprecated
    def get_depth(self, expression) -> int:
        if expression in self.variables:
            return 0
        
        _, left, right = expression

        return 1 + max(self.get_depth(left), self.get_depth(right))
    
    @deprecated
    def get_operator_count(self, expression) -> int:
        if expression in self.variables:
            return 0
        
        _, left, right = expression

        return 1 + self.get_operator_count(left) + self.get_operator_count(right)

    def get_depth_operator_count(self, expression) -> tuple[int, int]:
        if expression in self.variables:
            return (0, 0)
        
        _, left, right = expression

        left_stats, right_stats = self.get_depth_operator_count(left), self.get_depth_operator_count(right)

        return (
            1 + max(left_stats[0], right_stats[0]), 
            1 + left_stats[1] + right_stats[1]
        )


   