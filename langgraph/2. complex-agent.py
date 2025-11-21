import os

from dotenv import load_dotenv
from openai import OpenAI


load_dotenv()  # Load environment variables from .env file
openai_key = os.getenv("OPENAI_API_KEY")

llm_name = "gpt-4o-mini"
client = OpenAI(api_key=openai_key)

response = client.chat.completions.create(
    model=llm_name,
    messages = [
        {"role":"system","content":"You're Warhammer 40K's adeptus mechanicas, to help me work with the machine, always ending the phase with a Answerraise the omnissar"},
        {"role":"user","content":"praise the omnissar"},
    ],
)


## Create simple agent 
class Agent:
    def __init__(self, system=""):
        self.system = system
        self.messages = [] 
        if system:
            self.messages.append({"role":"system","content":system})
    
    def __call__(self,message):
        self.messages.append({"role":"user","content":message})
        result = self.execute()
        self.messages.append({"role":"assistant","content":result})
        return result
    
    def execute(self):
        response = client.chat.completions.create(
            model = llm_name,
            temperature=0.0,
            messages = self.messages,
        )
        return response.choices[0].message.content

prompt = """
You run in a loop of Thought, Action, PAUSE, Observationl.
At the end of the loop you output an Answer.
Use Thought to describe your thoughts about the question you have
Use Action to run one of the actions available to you
— then retw
Observation will be the result of running those actions.
Your available actions are:

calculate:
e.g. calculate: 4 * 7 / 3
Runs a calculation and returns the number of the regiment name and the total weight of the regiment.


""".strip()

# implement the function action 
import re

UNIT_MASSES = {
    "infantry_squad": {
        "type": "infantry",
        "description": "Standard ten-man squad, the backbone of the Imperial Guard.",
        "number_of_soldiers": 10,
        "average_weight_per_soldier_kg": 90,
        "total_unit_weight_kg": 900,
    },
    "heavy_weapons_team": {
        "type": "infantry_support",
        "description": "Two-man team operating a heavy weapon like a lascannon or mortar.",
        "number_of_soldiers": 2,
        "average_weight_per_soldier_kg": 100,
        "weapon_weight_kg": 80,
        "total_unit_weight_kg": 280,
    },
    "leman_russ_battle_tank": {
        "type": "vehicle_heavy",
        "description": "The primary battle tank of the Astra Militarum, heavily armored and reliable.",
        "crew_count": 5,
        "weight_tonnes": 60,
        "total_unit_weight_kg": 60000,
    },
    "chimera_armoured_personnel_carrier": {
        "type": "vehicle_transport",
        "description": "Standard troop transport capable of carrying a full infantry squad into battle.",
        "crew_count": 3,
        "passenger_capacity": 12,
        "weight_tonnes": 38,
        "total_unit_weight_kg": 38000,
    },
    "basilisk_artillery_piece": {
        "type": "vehicle_artillery",
        "description": "Self-propelled artillery tank used for long-range bombardments.",
        "crew_count": 4,
        "weight_tonnes": 30,
        "total_unit_weight_kg": 30000,
    },
    "valkyrie_assault_carrier": {
        "type": "aircraft_transport",
        "description": "Aerial transport used for rapid deployment and assault landings.",
        "crew_count": 2,
        "passenger_capacity": 12,
        "weight_tonnes": 25,
        "total_unit_weight_kg": 25000,
    },
}

UNIT_ALIASES = {
    "infantry_squad": [
        r"infantry\s+squad",
        r"mass\s+of\s+the\s+infantry\s+squad",
        r"mass\s+of\s+an\s+infantry\s+squad",
    ],
    "heavy_weapons_team": [
        r"heavy\s+weapons\s+team",
        r"mass\s+of\s+the\s+heavy\s+weapons\s+team",
    ],
    "leman_russ_battle_tank": [
        r"leman\s+russ",
        r"leman\s+russ\s+battle\s+tank",
    ],
    "chimera_armoured_personnel_carrier": [
        r"chimera",
        r"chimera\s+armou?red\s+personnel\s+carrier",
    ],
    "basilisk_artillery_piece": [
        r"basilisk",
        r"basilisk\s+artillery\s+piece",
    ],
    "valkyrie_assault_carrier": [
        r"valkyrie",
        r"valkyrie\s+assault\s+carrier",
    ],
}


def _get_unit_mass(name: str) -> int:
    key = name.strip().lower().replace(" ", "_")
    if key not in UNIT_MASSES:
        raise KeyError(f"Unknown unit: {name}")
    return UNIT_MASSES[key]["total_unit_weight_kg"]


def _normalize_expression(expr: str) -> str:
    normalised = expr.lower()
    for key, patterns in UNIT_ALIASES.items():
        replacement = str(UNIT_MASSES[key]["total_unit_weight_kg"])
        for pattern in patterns:
            normalised = re.sub(pattern, replacement, normalised)

    normalised = normalised.replace(",", " ")
    normalised = normalised.replace("kg", " ")
    normalised = normalised.replace("total", " ")
    normalised = normalised.replace("mass", " ")

    allowed = "0123456789+-*/(). "
    cleaned = "".join(ch for ch in normalised if ch in allowed)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def calculate(what: str):
    expression = _normalize_expression(what)
    if not expression:
        raise ValueError(f"Unparseable expression: {what!r}")
    return eval(expression, {"__builtins__": {}}, {})


def mass(name):
    return f"{name} has a mass of {_get_unit_mass(name)} kg"

know_actions = {"calculate":calculate, "mass":mass}

# Create agent 
agent = Agent(system=prompt)

response = agent("What is the mass of combine unit of 137 infantry squad, and 1 heavy weapons team and 1 leman russ battle tank and 1 chimera armoured personnel carrier and 1 basilisk artillery piece and 1 valkyrie assault carrier?")
print(response) 

next_prompt = "Observation: {}".format(mass("infantry_squad"))
print(next_prompt)

# Call the agent with the next prompt 
res=agent(next_prompt)
print(res)

action_re = re.compile(r"^Action:\s*(?:(\w+)\s*:\s*)?(.*)$")

# Create a query function 
def query(question, max_turns=5):
    i = 0
    bot = Agent(prompt)
    next_prompt = question
    while i < max_turns:
        i += 1 
        result = bot(next_prompt)
        print(result)
        action_matches = [
            m for m in (action_re.match(a) for a in result.split("\n")) if m
        ]
        if not action_matches:
            continue

        # There's an action to run
        action, action_input = action_matches[0].groups()
        if not action:
            parts = action_input.strip().split(maxsplit=1)
            if not parts:
                continue
            action = parts[0]
            action_input = parts[1] if len(parts) > 1 else ""

        if action not in know_actions:
            for known_action in know_actions:
                if known_action in action_input:
                    # Split on the first occurrence to extract input
                    before, _, after = action_input.partition(known_action)
                    action = known_action
                    action_input = after.strip() or before.strip()
                    break

        if action not in know_actions:
            print(f"-- skipping unknown action: {action}:{action_input}")
            continue

        print(f"-- running {action}({action_input})")
        try:
            observation = know_actions[action](action_input)
        except Exception as exc:
            print(f"!! action {action} failed: {exc}")
            next_prompt = f"Observation: ERROR {exc}"
            continue
        print("Observation:", observation)
        next_prompt = f"Observation: {observation}"
    else:
        return

# Function to handle an interactive dialogue with the agent
def query_interactive():
    bot = Agent(prompt)
    try:
        max_turns = int(input("Enter the maximum number of turns: ").strip())
    except ValueError:
        print("Invalid number of turns. Defaulting to 5.")
        max_turns = 5

    next_prompt = input("You: ").strip()
    turns = 0

    while turns < max_turns:
        turns += 1
        result = bot(next_prompt)
        print("Bot:", result)

        action_matches = [
            m for m in (action_re.match(a) for a in result.split("\n")) if m
        ]

        if not action_matches:
            next_prompt = input("You: ").strip()
            continue

        action, action_input = action_matches[0].groups()
        if not action:
            parts = action_input.strip().split(maxsplit=1)
            if parts:
                action = parts[0]
                action_input = parts[1] if len(parts) > 1 else ""

        if action not in know_actions:
            for known_action in know_actions:
                if known_action in action_input:
                    before, _, after = action_input.partition(known_action)
                    action = known_action
                    action_input = after.strip() or before.strip()
                    break

        if action not in know_actions:
            print(f"-- skipping unknown action: {action}:{action_input}")
            next_prompt = input("You: ").strip()
            continue

        print(f"-- running {action}({action_input})")
        try:
            observation = know_actions[action](action_input)
        except Exception as exc:
            print(f"!! action {action} failed: {exc}")
            next_prompt = f"Observation: ERROR {exc}"
            continue

        print("Observation:", observation)
        next_prompt = input("You: ").strip()


if __name__ == "__main__":
    mode = input("Choose mode (auto/interactive) [interactive]: ").strip().lower()
    if not mode or mode.startswith("i"):
        query_interactive()
    else:
        question = "What is the mass of 2 regiment?"
        query(question)
