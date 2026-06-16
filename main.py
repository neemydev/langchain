from fastapi import FastAPI
import uvicorn 
import json
app = FastAPI()

@app.get("/")
def root():
    return {"message": "Wellcome to My Store API! "}


#----------------------------------------Backend SERVICES  ______________________________________
def _read_products()-> list[dict]:
 with open("backend/data/products.json", "r") as file:  # make sure the file exists
    return json.load(file)

def _write_products(products: list[dict]) -> None:
    with open("backend/data/products.json", "w") as file:
        json.dump(products, file, indent=2)

def get_all()-> list[dict]:
    """Load some products into the database at startup."""
    products = _read_products()
    return products



def get_product_by_id(product_id: int) -> dict | None:
    """Find a product by id, or return None if not found."""
    products = get_all()
    for product in products:
        if product["id"] == product_id:
            return product
    return None

def create_product(product: dict) -> dict:
    """Add a new product to the database."""
    products = get_all()
    product["id"] = max([p["id"] for p in products]) + 1 if products else 1
    products.append(product)
    _write_products(products)
    return product

def update_product(product_id: int, data: dict) -> dict | None:
    """Update an existing product, or return None if not found."""
    products = get_all()
    for i, product in enumerate(products):
        if product["id"] == product_id:
            products[i] = {"id": product_id, **data}
            _write_products(products)
            return products[i]
    return None
#-------------------------------------------------------------------------------------------

#----------------------------------------Backend API  ______________________________________

@app.get("/products")
def get_products():
    products = get_all()
    return  products


@app.get("/products/{product_id}")
def get_product(product_id: int):
    product = get_product_by_id(product_id)
    if product:
        return product
    return {"error": "Product not found"}, 404


@app.post("/products")
def add_product(product: dict):
    product = create_product(product)
    return product, 201

@app.put("/products/{product_id}")
def update_product_endpoint(product_id: int, data: dict):
    updated_product = update_product(product_id, data)
    if updated_product:
        return updated_product
    return {"error": "Product not found"}, 404

