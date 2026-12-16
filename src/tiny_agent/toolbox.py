import random


def multiply(a: str, b: str) -> float:
    """Multiply two values."""
    return float(a) * float(b)

def get_weather(location: str) -> str:
    """Get the weather using a `location` parameter."""
    temperature = random.randint(10, 30)
    status = random.choice(["Sunny", "Cloudy", "Rainy"])
    return f"Weather in {location}: {status}, {temperature}℃"
