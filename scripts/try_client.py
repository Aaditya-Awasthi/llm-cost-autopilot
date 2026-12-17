from dotenv import load_dotenv

from autopilot.client import send_request
from autopilot.registry import load_registry

load_dotenv()

for name, config in load_registry().items():
    result = send_request("What is 17 + 25? Answer briefly.", config)
    print(name, "->", result)