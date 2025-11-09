from src.AgentBase import AgentBase
from src.Board import Board
from src.Move import Move
from src.Colour import Colour
from src.Tile import Tile
#from agents.Group1.Node import Node
import random

    
class ValidRandomAgent(AgentBase):
    def __init__(self, colour: Colour):
        super().__init__(colour)

    def make_move(self, turn: int, board: Board, opp_move: Move | None) -> Move:
        return self.valid_random_move(board)
    
    
    def getAvailableMoves(self, board: Board) -> list:
        """
        Returns a list of tuples containing (x,y) positions of the available moves.
        Does not return instances of Move class. Only returns coordinates.
        """
        tiles = []
        for i in range(board.size):
            for j in range(board.size):
                if board.tiles[i][j].colour == None:
                    tiles.append((i, j))
        
        return tiles

    
    def valid_random_move(self, board) -> Move:
        #print("Making Random Move..")
        available_moves = self.getAvailableMoves(board)
        if available_moves:
            random_x, random_y = available_moves[random.randint(0, len(available_moves)-1)]
            return Move(random_x, random_y)
        return 'No Moves Available'
 