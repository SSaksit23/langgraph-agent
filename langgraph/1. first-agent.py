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
def calculate(what):
    return eval(what)

def mass(name):
    masses = {
         "infantry_squad": {
        "type": "infantry",
        "description": "Standard ten-man squad, the backbone of the Imperial Guard.",
        "number_of_soldiers": 10,
        "average_weight_per_soldier_kg": 90,  # Body + equipment
        "total_unit_weight_kg": 900
    },
    "heavy_weapons_team": {
        "type": "infantry_support",
        "description": "Two-man team operating a heavy weapon like a lascannon or mortar.",
        "number_of_soldiers": 2,
        "average_weight_per_soldier_kg": 100,  # Heavier equipment load
        "weapon_weight_kg": 80,
        "total_unit_weight_kg": 280
    },
    "leman_russ_battle_tank": {
        "type": "vehicle_heavy",
        "description": "The primary battle tank of the Astra Militarum, heavily armored and reliable.",
        "crew_count": 5,
        "weight_tonnes": 60,
        "total_unit_weight_kg": 60000
    },
    "chimera_armoured_personnel_carrier": {
        "type": "vehicle_transport",
        "description": "Standard troop transport capable of carrying a full infantry squad into battle.",
        "crew_count": 3,
        "passenger_capacity": 12,
        "weight_tonnes": 38,
        "total_unit_weight_kg": 38000
    },
    "basilisk_artillery_piece": {
        "type": "vehicle_artillery",
        "description": "Self-propelled artillery tank used for long-range bombardments.",
        "crew_count": 4,
        "weight_tonnes": 30,
        "total_unit_weight_kg": 30000
    },
    "valkyrie_assault_carrier": {
        "type": "aircraft_transport",
        "description": "Aerial transport used for rapid deployment and assault landings.",
        "crew_count": 2,
        "passenger_capacity": 12,
        "weight_tonnes": 25,  # Empty weight estimate
        "total_unit_weight_kg": 25000   

    }
    }
    return f"{name} has a mass of {masses[name]['total_unit_weight_kg']} kg"

know_actions = {"calculate":calculate, "mass":mass}

# Create agent 
agent = Agent(system=prompt)

response = agent("What is the mass of combine unit of 137 infantry squad, and 1 heavy weapons team and 1 leman russ battle tank and 1 chimera armoured personnel carrier and 1 basilisk artillery piece and 1 valkyrie assault carrier?")
print(response) 