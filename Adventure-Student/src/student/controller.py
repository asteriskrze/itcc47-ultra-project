"""Select one public action from each immutable world observation."""
from collections import deque

from src.api import Position, WorldAction, WorldActionType

MOVES = (
    (WorldActionType.MOVE_NORTH, -1, 0),
    (WorldActionType.MOVE_SOUTH, 1, 0),
    (WorldActionType.MOVE_WEST, 0, -1),
    (WorldActionType.MOVE_EAST, 0, 1),
)
MAX_STATES = 250000


class AgentController:
    """A new controller is constructed for each run; arrival still needs EXIT."""

    def __init__(self) -> None:
        pass

    def choose_action(self, state, agent_id):
        plan = self.find_best_plan(state)
        if plan:
            return plan[0]
        if state.agent_position == state.exit_position:
            return WorldAction(WorldActionType.EXIT)
        return WorldAction.wait()

    def find_best_plan(self, state):
        level = state.level
        allowed = set(state.allowed_actions)
        artifacts = {a.artifact_id: a for a in level.artifacts}
        patrol_ids = [p.enemy_id for p in level.patrols]
        enemies = {e.enemy_id: e for e in level.enemies if e.enemy_id not in patrol_ids}
        patrol_paths = self.read_patrols(state)
        time_matters = len(patrol_paths) > 0
        last_turn = state.max_turns
        if state.deadline_turn is not None:
            last_turn = min(last_turn, state.deadline_turn)

        start = (state.agent_position, frozenset(state.collected_artifact_ids),
                 frozenset(state.defeated_enemy_ids), state.turn if time_matters else 0)
        came_from = {start: None}
        queue = deque([(start, state.turn)])
        best_finish = None

        while queue and len(came_from) < MAX_STATES:
            current, turn = queue.popleft()
            position, collected, defeated, _ = current

            if position == level.exit and WorldActionType.EXIT in allowed and turn + 1 <= last_turn:
                points = self.final_points(state, artifacts, enemies, collected, defeated, turn + 1)
                if best_finish is None or points > best_finish[0]:
                    best_finish = (points, current)

            if turn + 1 > last_turn:
                continue

            danger_now = self.patrol_tiles(patrol_paths, turn - state.turn)
            danger_next = self.patrol_tiles(patrol_paths, turn + 1 - state.turn)
            for action, new_position, new_collected, new_defeated in self.possible_steps(
                    state, allowed, artifacts, enemies, current, danger_now, danger_next, time_matters):
                new_key = (new_position, new_collected, new_defeated, turn + 1 if time_matters else 0)
                if new_key not in came_from:
                    came_from[new_key] = (current, action)
                    queue.append((new_key, turn + 1))

        if best_finish is None:
            return []
        return self.rebuild_plan(came_from, best_finish[1])

    def read_patrols(self, state):
        phases = {}
        for seen in state.enemy_observations:
            if seen.phase is not None:
                phases[seen.enemy_id] = seen.phase
        paths = []
        for patrol in state.level.patrols:
            phase = phases.get(patrol.enemy_id, patrol.initial_phase)
            paths.append((patrol.positions, phase))
        return paths

    def patrol_tiles(self, patrol_paths, turns_ahead):
        tiles = set()
        for positions, phase in patrol_paths:
            tiles.add(positions[(phase + turns_ahead) % len(positions)])
        return tiles

    def final_points(self, state, artifacts, enemies, collected, defeated, turn):
        penalties = sum(enemies[i].encounter_penalty for i in defeated if i in enemies)
        reward = sum(artifacts[i].value for i in collected if i in artifacts)
        extra = max(0, turn + penalties - state.baseline_cost)
        if extra >= state.zero_score_excess:
            return 0
        return max(0, state.base_points + reward - state.deduction_rate * extra)

    def possible_steps(self, state, allowed, artifacts, enemies, current,
                       danger_now, danger_next, time_matters):
        position, collected, defeated, _ = current
        steps = []
        blocked = [enemies[i].position for i in enemies if i not in defeated]

        for action_type, dr, dc in MOVES:
            target = Position(position.row + dr, position.column + dc)
            if action_type not in allowed or not state.is_traversable(target):
                continue
            if target in blocked or target in danger_now or target in danger_next:
                continue
            steps.append((WorldAction(action_type), target, collected, defeated))

        if position in danger_next:
            return steps

        if WorldActionType.COLLECT in allowed:
            for artifact_id, artifact in artifacts.items():
                if artifact.position == position and artifact_id not in collected:
                    action = WorldAction(WorldActionType.COLLECT, target_id=artifact_id)
                    steps.append((action, position, collected | {artifact_id}, defeated))

        if WorldActionType.ENGAGE in allowed:
            for enemy_id, enemy in enemies.items():
                if enemy_id not in defeated and enemy.position.manhattan_distance(position) == 1:
                    action = WorldAction(WorldActionType.ENGAGE, target_id=enemy_id)
                    steps.append((action, position, collected, defeated | {enemy_id}))

        if time_matters and WorldActionType.WAIT in allowed:
            steps.append((WorldAction.wait(), position, collected, defeated))
        return steps

    def rebuild_plan(self, came_from, finish):
        actions = []
        current = finish
        while came_from[current] is not None:
            current, action = came_from[current]
            actions.append(action)
        actions.reverse()
        actions.append(WorldAction(WorldActionType.EXIT))
        return actions