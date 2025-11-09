import subprocess
import re

def run_hex_simulation(n):
    player_wins = {"Alice": 0, "Bob": 0}
    total_time = 0

    for i in range(n):
        print(f"Running game {i + 1}/{n}...")
        # Run the command
        result = subprocess.run(
            ["python3", "Hex.py", "-p1", "agents.Group1.MCTS_agent MCTS_agent", "-p2", "agents.Group1.MCTS_agent MCTS_agent"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True
        )

        # Parse output for winner and time
        output = result.stdout
        match_winner = re.search(r"winner,(Alice|Bob),WIN", output)
        match_time = re.search(r"Total Game Time: ([\d\.]+)s", output)

        if match_winner:
            winner = match_winner.group(1)
            player_wins[winner] += 1

        if match_time:
            total_time += float(match_time.group(1))

    print("\nSimulation Results:")
    for player, wins in player_wins.items():
        print(f"{player} wins: {wins}")
    print(f"Total games: {n}")
    print(f"Average game time: {total_time / n:.2f}s")

if __name__ == "__main__":
    num_games = int(input("Enter the number of games to simulate: "))
    run_hex_simulation(num_games)