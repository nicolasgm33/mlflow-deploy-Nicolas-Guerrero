.RECIPEPREFIX := >

install:
>python -m pip install --upgrade pip
>pip install -r requirements.txt

format:
>black train.py validate.py

train:
>python train.py

validate:
>python validate.py

eval: validate

all: install format train validate
