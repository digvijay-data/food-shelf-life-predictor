"""Food Quality & Shelf-Life Predictor."""

from .products import PRODUCT_NAMES, PRODUCTS, get_product
from .simulate import generate_dataset, kinetic_shelf_life, quality_status

__all__ = ["PRODUCTS", "PRODUCT_NAMES", "get_product", "generate_dataset", "kinetic_shelf_life", "quality_status"]
__version__ = "1.0.0"
