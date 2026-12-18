def validate_records(records: list, schema: list) -> list:
    """
    Returns a list of result dictionaries.
    """
    # Write code here
    pass
    
def validate_records(records: list, schema: list) -> list:
    results = []

    for index, record in enumerate(records):
        errors = []

        for field in schema:
            column = field["column"]
            expected = field["type"]
            nullable = field["nullable"]

            if column not in record:
                errors.append(f"{column}: missing")
                continue

            value = record[column]

            if value is None:
                if not nullable:
                    errors.append(f"{column}: null")
                continue

            if expected == "int":
                valid_type = type(value) is int
            elif expected == "float":
                valid_type = type(value) in (int, float)
            elif expected == "str":
                valid_type = type(value) is str
            else:
                valid_type = False

            if not valid_type:
                actual = type(value).__name__
                errors.append(
                    f"{column}: expected {expected}, got {actual}"
                )
                continue

            if expected in ("int", "float"):
                if (
                    ("min" in field and value < field["min"])
                    or
                    ("max" in field and value > field["max"])
                ):
                    errors.append(f"{column}: out of range")

        results.append({
            "record_index": index,
            "is_valid": len(errors) == 0,
            "errors": errors
        })

    return results
    