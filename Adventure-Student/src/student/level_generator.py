"""Generate a canonical initial level using an injected terrain generator."""

import random
from collections import deque

from src.api import (
    LevelDefinition,
    LevelSpecification,
    TerrainGeneratorContract,
    TerrainTopology,
    Position,
    GenerationFailure,
    to_character_definition,
    to_artifact_definition,
    to_enemy_definition,
)

from .character import Character
from .artifact import Artifact
from .enemy import Enemy


DIRECTIONS = (
    (-1, 0),
    (1, 0),
    (0, -1),
    (0, 1),
)

# TerainGenerator is located at api-> _contract.py
# inside TerainGeneratorContracts it used TerainGeneratorSpecs located at -> _Values.py
# The LevelGenerator receives and stores the terrain generator,
# making it readily available whenever terrain generation is needed.
class LevelGenerator:
    """Generate a level using the supplied terrain generator."""

    def __init__(self, terrain_generator: TerrainGeneratorContract) -> None:
        self._terrain_generator = terrain_generator

# Responsible for checking the number of walkable path in the terain generated
# it store it on open_tiles, we used for loop with range to look though all the tiles in
# the terain and determain if its a open tile though terain.is_traversable(position)
# the is_traversable method is located in _value.py basically what it does is
# take the value we have check 2 parameter, 1 is if the value is inside the boundery
# 2 check if its a dot denoted "." or a wall denoted "#" is_traversable return ether True/False
# if the 2 condition is True then it will return the True, else return false -> meaning its ether
# outside the boundery or its a wall which will not be append in the list.
    def _get_open_tiles(self, terrain):
        """Return all traversable positions in row-major order."""

        open_tiles = []

        for row in range(terrain.rows):
            for column in range(terrain.columns):
                position = Position(row, column)

                if terrain.is_traversable(position):
                    open_tiles.append(position)

        return open_tiles

# Responsible for checking the current positions neighbors if its a open tiles or not
# if its a open tiles it is append on the list, Basically it checks the tile next to the
# tile the character occupied from up down left and right, 
    def _get_neighbors(self, terrain, position):
        """Return all traversable neighboring positions."""

        neighbors = []

        for row_change, column_change in DIRECTIONS:
            neighbor = Position(
                position.row + row_change,
                position.column + column_change
            )

            if terrain.is_traversable(neighbor):
                neighbors.append(neighbor)

        return neighbors

# As said this method find the shortest walkable distance
    def _get_distances(self, terrain, start, blocked_edge=None):
        """Calculate shortest distances using breadth-first search."""

        distances = {start: 0}
        queue = deque([start])

        while queue:
            current = queue.popleft()

            for neighbor in self._get_neighbors(terrain, current):
                if blocked_edge is not None:
                    edge = frozenset((current, neighbor))

                    if edge == blocked_edge:
                        continue

                if neighbor not in distances:
                    distances[neighbor] = distances[current] + 1
                    queue.append(neighbor)

        return distances

# Look for alternative path in case of the shortest path is block
    def _has_alternate_path(self, terrain, start, exit_position):
        """Check whether another route exists between the endpoints."""

        distances = self._get_distances(terrain, start)

        if exit_position not in distances:
            return False

        # Reconstruct one shortest route from the exit to the start.
        path = [exit_position]
        current = exit_position

        while current != start:
            for neighbor in self._get_neighbors(terrain, current):
                if distances.get(neighbor) == distances[current] - 1:
                    path.append(neighbor)
                    current = neighbor
                    break

        # Block each route edge in turn and check if another route remains.
        for index in range(len(path) - 1):
            edge = frozenset((path[index], path[index + 1]))
            new_distances = self._get_distances(
                terrain, start, blocked_edge=edge
            )

            if exit_position in new_distances:
                return True

        return False

# measure how many branching paths and dead ends exist in the generated map.
    def _get_graph_counts(self, terrain):
        """Count branch tiles and dead-end tiles."""

        branches = 0
        dead_ends = 0

        for position in self._get_open_tiles(terrain):
            neighbor_count = len(self._get_neighbors(terrain, position))

            if neighbor_count >= 3:
                branches += 1
            elif neighbor_count == 1:
                dead_ends += 1

        return branches, dead_ends

    def _choose_endpoints(self, terrain, specification, rng):
        """Choose distinct valid start and exit positions."""

        open_tiles = self._get_open_tiles(terrain)
        topology = specification.terrain_spec.topology

        # Straight and bent paths must use their two endpoint tiles.
        if topology in (
            TerrainTopology.STRAIGHT_PATH,
            TerrainTopology.BENT_PATH
        ):
            endpoints = [
                position
                for position in open_tiles
                if len(self._get_neighbors(terrain, position)) == 1
            ]

            if len(endpoints) != 2:
                return None

            pairs = [
                (endpoints[0], endpoints[1]),
                (endpoints[1], endpoints[0])
            ]
        else:
            pairs = [
                (start, exit_position)
                for start in open_tiles
                for exit_position in open_tiles
                if start != exit_position
            ]

        rng.shuffle(pairs)

        # These counts depend only on the terrain, so calculate them once.
        branches, dead_ends = self._get_graph_counts(terrain)

        if branches < specification.min_branch_tiles:
            return None

        if dead_ends > specification.max_dead_end_tiles:
            return None

        for start, exit_position in pairs:
            distances = self._get_distances(terrain, start)

            if exit_position not in distances:
                continue

            route_length = distances[exit_position]

            if not (
                specification.min_route_moves
                <= route_length
                <= specification.max_route_moves
            ):
                continue

            if (
                specification.require_alternate_path
                and not self._has_alternate_path(
                    terrain, start, exit_position
                )
            ):
                continue

            return start, exit_position

        return None

    def _create_entities(
        self,
        terrain,
        specification,
        start,
        exit_position,
        rng
    ):
        """Create the requested artifacts and enemies."""

        open_tiles = self._get_open_tiles(terrain)

        # Enemies cannot occupy the starting position.
        enemy_tiles = [
            position for position in open_tiles
            if position != start
        ]

        # Remove both endpoints when endpoint placement is not allowed.
        if not specification.allow_entities_on_endpoints:
            open_tiles = [
                position for position in open_tiles
                if position != start and position != exit_position
            ]
            enemy_tiles = open_tiles.copy()

        total_entities = (
            specification.artifact_count + specification.enemy_count
        )

        if not specification.allow_entity_overlap:
            if total_entities > len(open_tiles):
                return None

            if specification.enemy_count > len(enemy_tiles):
                return None

            rng.shuffle(open_tiles)

            artifact_positions = open_tiles[:specification.artifact_count]
            remaining_tiles = open_tiles[specification.artifact_count:]

            enemy_positions = [
                position for position in remaining_tiles
                if position in enemy_tiles
            ][:specification.enemy_count]

            if len(enemy_positions) != specification.enemy_count:
                return None

        else:
            if total_entities > 0 and not open_tiles:
                return None

            if specification.enemy_count > 0 and not enemy_tiles:
                return None

            artifact_positions = [
                rng.choice(open_tiles)
                for _ in range(specification.artifact_count)
            ]
            enemy_positions = [
                rng.choice(enemy_tiles)
                for _ in range(specification.enemy_count)
            ]

        artifacts = tuple(
            Artifact(
                artifact_id=f"artifact-{index}",
                position=position,
                value=rng.randint(
                    specification.artifact_value_min,
                    specification.artifact_value_max
                )
            )
            for index, position in enumerate(artifact_positions)
        )

        enemies = tuple(
            Enemy(
                enemy_id=f"enemy-{index}",
                position=position,
                encounter_penalty=rng.randint(
                    specification.enemy_penalty_min,
                    specification.enemy_penalty_max
                )
            )
            for index, position in enumerate(enemy_positions)
        )

        return artifacts, enemies

    def generate_level(
        self,
        specification: LevelSpecification,
        seed: int
    ) -> LevelDefinition:
        """Generate and return the initial level."""

        if type(seed) is not int or seed < 0:
            raise ValueError("Seed must be a nonnegative integer.")

        # Each attempt uses its own deterministic random generator.
        for attempt in range(specification.max_attempts):
            attempt_seed = seed + attempt
            rng = random.Random(attempt_seed)

            terrain = self._terrain_generator.generate_terrain(
                specification.terrain_spec,
                attempt_seed
            )

            endpoints = self._choose_endpoints(
                terrain, specification, rng
            )

            if endpoints is None:
                continue

            start, exit_position = endpoints

            entities = self._create_entities(
                terrain,
                specification,
                start,
                exit_position,
                rng
            )

            if entities is None:
                continue

            artifacts, enemies = entities

            return LevelDefinition(
                level_id=specification.level_id,
                profile_id=specification.profile_id,
                seed=seed,
                terrain=terrain,
                start=start,
                exit=exit_position,
                character=to_character_definition(
                    Character(specification.agent_id)
                ),
                artifacts=tuple(to_artifact_definition(a) for a in artifacts),
                enemies=tuple(to_enemy_definition(e) for e in enemies),
                patrols=()
            )

        raise GenerationFailure(
            "LevelGenerator",
            "Could not generate a valid level within the allowed attempts."
        )