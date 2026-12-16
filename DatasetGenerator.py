from Math2Torch.AST import AbstractSyntaxTree
import random
import pandas as pd

class DatasetGenerator():
    def __init__(self, ast: AbstractSyntaxTree | None = None, random_seed: int = 42):
        if ast is None:
            ast = AbstractSyntaxTree(p_leaf=0.2)
        self.ast = ast
        self.random_seed = random_seed
    
    def generate_dataset(self, num_samples: int = 10_000, max_depth: int | range = 3) -> None:
        random.seed(self.random_seed)
        dataset = {} # use dict for ordering for reproducability

        max_iters = max(10_000_000_000, num_samples*100)

        iters = 0
        while len(dataset) < num_samples and iters < max_iters:
            iters += 1

            depth = random.choice(max_depth) if isinstance(max_depth, range) else max_depth
            expr = self.ast.generate_expression(max_depth=depth)

            dataset[expr] = None
        
        if len(dataset) < num_samples:
            raise RuntimeError(
                f"Generated only {len(dataset)}/{num_samples} unique expressions after {iters} iterations."
            )

        return dataset
    
    def render_dataset(self, dataset: set | None = None) -> pd.DataFrame:
        if dataset is None:
            dataset = self.generate_dataset()

        records = [
            (
                expr,
                self.ast.to_latex(expr),
                self.ast.to_torch(expr),
                *self.ast.get_depth_operator_count(expr)
            )
            for expr in dataset
        ]
        
        return pd.DataFrame(records, columns=["ast", "latex", "torch", "depth", "num_operators"])