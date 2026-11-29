import subprocess


class Environment: 
    def execute(self, command: str):
        
        result = subprocess.run(
            ["bash", "-c", command],
            capture_output=True,
            text=True,
            timeout=30
        )

        return {
            "output": result.stdout,
            "error": result.stderr,
            "returncode" : result.returncode,
        }
