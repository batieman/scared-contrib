test +args="":
    pytest {{args}} -o log_cli=True tests

test-single args="" file="" func="":
    pytest {{args}} -o log_cli=True {{file}}::{{func}}

lint:
    ruff check --fix .
    ruff format .
