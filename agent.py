from model import Model

class Agent: 
    def __init__(self, model: Model):   
        self.model = model
        self.messages = []

    def add_message(self, role: str, content: str):
        self.messages.append({
            "role": role,
            "content": content
        })

    def query(self):
        response = self.model.query(self.messages)
        self.messages.append(response)
        return response

    def run(self, task: str): 
        self.messages = []

        self.add_message("system", "You are a helpful coding assistant.")
        self.add_message("user", task)

        return self.query()

    

        
         
        