# Q-Learning

Implement Q-learning, then the exploring agent from the book, and see how differently the
two of them go about finding the same policy.

## Setup

```
conda env create -f environment.yml
conda activate ai-search
```

## Files

| File | |
| --- | --- |
| `reinforcement_learning.py` | Your code. |
| `main.py` | Trains an agent and draws what it learned. |
| `tests/` | The grading tests. |
| `environment.yml` | The course environment. |
| `env.py` | Test worlds. |

## Tasks

1. Implement `greedy_action` and `epsilon_greedy`.
2. Implement `q_learning_update`.
3. Implement `train_q_learning`.
4. Implement `learning_rate`, `exploration_value`, `optimistic_action` and
   `train_optimistic`.
5. Implement `to_array`, `state_values` and `greedy_policy`, and train on a large world.

## The table

A Q-table is a dictionary keyed by `(state, action)`. A pair that is missing from it has
value `0.0`, so read it with `q.get((state, action), 0.0)` rather than `q[state, action]`.
Both update functions change the table in place and return nothing.

The same table can be held as a numpy array with one row per state and one column per
action. `to_array` builds that array, and `state_values` and `greedy_policy` reduce it to
one number per state. Those two run on tables of half a million rows, so they work on the
whole array at once rather than a row at a time.

## The environment

Use only these four:

| | |
| --- | --- |
| `env.actions` | the actions, always in the same order |
| `env.reset()` | starts a new episode, returns the first state |
| `env.step(action)` | returns `(next_state, reward, done)` |
| `env.is_terminal(state)` | whether the episode is over in that state |

Three more describe the shape of a table:

| | |
| --- | --- |
| `env.states()` | every state, in the order a table's rows use |
| `env.n_states` | how many states there are |
| `env.state_index(state)` | the row this state occupies |

A state is a `(column, row)` pair with `(1, 1)` at the bottom left. Reward is paid on the
move: stepping onto an ordinary square costs a little, stepping onto a terminal square pays
what that square is worth. When `step` returns `done` the episode is over, and calling
`step` again before `reset` is an error.

## Pseudocode

```
function GREEDY-ACTION(Q, s, actions) returns an action
    best <- the largest Q[s, a] over a in actions
    return the first a in actions with Q[s, a] = best

function EPSILON-GREEDY(Q, s, actions, epsilon, rng) returns an action
    if rng.RANDOM() < epsilon then
        return an action drawn uniformly from actions, the greedy one included
    return GREEDY-ACTION(Q, s, actions)

function Q-LEARNING-UPDATE(Q, s, a, r, s', actions, alpha, gamma, done)
    if done then
        target <- r
    else
        target <- r + gamma max_a' Q[s', a']
    Q[s, a] <- Q[s, a] + alpha (target - Q[s, a])

function Q-LEARNING(env, episodes, alpha, gamma, epsilon, rng) returns a table Q
    Q <- an empty table of action values, every missing entry counting as 0
    repeat episodes times
        s <- env.RESET()
        repeat
            a <- EPSILON-GREEDY(Q, s, env.ACTIONS, epsilon, rng)
            s', r, done <- env.STEP(a)
            Q-LEARNING-UPDATE(Q, s, a, r, s', env.ACTIONS, alpha, gamma, done)
            s <- s'
        until done
    return Q

function LEARNING-RATE(n) returns a learning rate
    return 1 / n

function EXPLORATION-VALUE(u, n, r+, N_e) returns a value
    if n < N_e then
        return r+
    return u

function OPTIMISTIC-ACTION(Q, N, s, actions, r+, N_e) returns an action
    best <- the largest EXPLORATION-VALUE(Q[s, a], N[s, a], r+, N_e) over a in actions
    return the first a in actions reaching best

function EXPLORING-AGENT(env, episodes, gamma, r+, N_e) returns a table Q and counts N
    Q <- an empty table of action values, every missing entry counting as 0
    N <- an empty table of counts, every missing entry counting as 0
    repeat episodes times
        s <- env.RESET()
        repeat
            a <- OPTIMISTIC-ACTION(Q, N, s, env.ACTIONS, r+, N_e)
            s', r, done <- env.STEP(a)
            N[s, a] <- N[s, a] + 1
            Q-LEARNING-UPDATE(Q, s, a, r, s', env.ACTIONS,
                              LEARNING-RATE(N[s, a]), gamma, done)
            s <- s'
        until done
    return Q, N

function TO-ARRAY(Q, env) returns an array of env.N-STATES rows by |env.ACTIONS| columns
    table <- an array of zeros of that shape
    for each pair (s, a) in Q do
        table[env.STATE-INDEX(s), the position of a in env.ACTIONS] <- Q[s, a]
    return table

function STATE-VALUES(table) returns an array of one value per state
    return the largest value in each row

function GREEDY-POLICY(table) returns an array of one column per state
    return the column holding the largest value in each row,
        ties going to the lowest column
```

The exploring agent is from AIMA Figure 22.8. Instead of exploring at random, `f` reports any pair tried fewer than `N_e`
times as being worth `r+`, an optimistic figure, so the agent goes and tries it; once a pair
has been tried `N_e` times `f` reports what the table actually says. And instead of a fixed
learning rate, a pair's first visit moves its value the whole way to the target and later
visits move it less and less.

It draws no random numbers, so on a world whose moves are reliable the same run happens
every time.

## Requirements

- A pair missing from the table counts as `0.0`.
- `greedy_action` breaks ties by the order of `actions`, so the earliest best action wins.
- `epsilon_greedy` draws its random action uniformly from every action, the greedy one included.
- Draw every random number from the `rng` you are passed, never from `random` directly.
- When `done` is true there is no next state to back up from, so the target is the reward alone.
- Both update functions change the table in place.
- `to_array` puts `q[state, action]` at row `env.state_index(state)` and the column
  `env.actions` holds that action at. Every pair missing from the table is `0.0`.
- `greedy_policy` returns columns, not action names, and breaks ties toward the lowest
  column, which is the rule `greedy_action` already follows.
- Count the visit before you use it, so a pair's first visit has a learning rate of 1.
- `optimistic_action` breaks ties by the order of `actions`, as `greedy_action` does. On an
  empty table every action ties.
- `train_optimistic` returns the pair `(q, counts)`.

## Testing

```
pytest                                 # all tests
pytest -k TestQLearningUpdate          # one part
```

The other four classes are `TestActionSelection`, `TestQLearningTraining`,
`TestOptimisticAgent` and `TestArrayTable`.

## Visualizations

```
python main.py grid       # the policy and values learned on a 4x3 grid
python main.py cliff      # the route Q-learning takes along a cliff
python main.py big        # a 30x30 world, drawn from the array form of the table
python main.py explore    # the exploring agent's policy, and how often it tried each square
```

Each takes `--episodes`, `--gamma` and `--seed`; `grid`, `cliff` and `big` also take
`--alpha` and `--epsilon`, `big` takes `--size`, and `explore` takes `--r-plus` and `--n-e`.

## Submission

Submit `reinforcement_learning.py` through github.

## Grading

| Component | Points |
| --- | --- |
| Action selection | 15 |
| The Q-learning update | 20 |
| Training with Q-learning | 25 |
| Directed exploration | 20 |
| The table as an array | 20 |
| **Total** | **100** |

Code that special-cases a particular state or world earns no credit for that part.
