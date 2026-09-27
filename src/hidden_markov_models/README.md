# Hidden Markov model

## About:
This file summarizes the math behind the hidden Markov model, and provides details about its implementation.
All code was written by [Collin Giles](https://github.com/Cgiles8773), with some assistance and boilerplate via Claude Code.

## References:
[Speech and Language Processing](https://web.stanford.edu/~jurafsky/slp3/A.pdf) by Daniel Jurafsky & James H. Martin
    
This is a wonderful resource that succinctly details the math behind HMMs, and was my main reference for this part of the project.

## What is an HMM?
A Hidden Markov Model is a way to model a sequence where you can observe one thing, but really want to know about a different, hidden thing that's driving it. In the text-to-speech case, we observe a sequence of text and want to infer the sequence of phonemes that produced them (How are they pronounced?: Google 'heteronyms') - you can't see the phonemes directly, only the "evidence" they leave behind.

The model assumes two sequences move together through time discretely: a hidden state sequence (the thing you want to know about, like phonemes) and an observation sequence (the thing you can observe, like text). At each time step, the model is in some hidden state, which probabilistically decides both what gets observed at that step and which state comes next. The "Markov" part means the next state only depends on the current one, not the whole history — this simplification is what makes the math below tractable.

The rest of this document defines the pieces of that model, then covers two problems: finding the most likely hidden sequence given observations (Viterbi's algorithm), and learning the model's probabilities from labelled data (supervised training).

## Components:
   $Q = q_1, q_2, \dots, q_N$, A set of $N$ states — these are the hidden things you're trying to infer (e.g. phonemes)

   $A = a_{11}, \dots, a_{ij}, \dots, a_{NN}$, A transition probability matrix $A$, where each $a_{ij}$ represents the probability of moving from state $i$ to state $j$, such that the sum of each row's probabilities = 1 — this captures how likely the hidden process is to move from one state to another

   $B=b_i(o_t)$, A sequence of observation likelihoods/emission probabilities, each expressing the probability of an observation $o_t$ given a particular state — this captures how likely each state is to produce the thing you actually observe

   $\pi=\pi_1,\pi_2 ,\dots, \pi_N$, an initial probability distribution over states. $\pi_i$ is the probability that the Markov chain will start in state $i$

## Functions:
### The Viterbi Algorithm
Given an HMM $\lambda=(A,B)$ and a sequence of observations $O=o_1,o_2,\dots,o_T$, find the **most probable** sequence of states $Q=q_1,q_2,\dots,q_T$

Naively, you could check every possible state sequence and pick the most likely one, but the number of sequences grows exponentially with $T$. Viterbi avoids this with dynamic programming: the best path *up to* a given state at time $t$ only depends on the best paths up to each state at time $t-1$, so instead of recomputing from scratch, the algorithm builds the best path incrementally, keeping only the single best route into each state at each time step and reusing that work at the next step.

By looking at what the most likely path is at each step (observation) we dynamically construct the most probable path that the Markov chain took ($Q$), that would result in the observations in $O$

*Pseudocode*

let $v_{t-1}(i)$ = The previous Viterbi path probability from the previous time step $t-1$ = `viterbi[i, t-1]`

let $a_{ij}$ = the transition probability from a previous state $q_i$ to the current state $q_j$ = `tr_prob[i, j]`

let $b_j(o_t)$ = State observation likelihood of $o_t$ given the state $j$ = $P(o_t|j)$ = `sol(o, j)`

let $\pi_j$ = The initial probability that the Markov chain starts in state $j$ = `pi[j]`

```
Viterbi(O, a set of N states) -> best_path, best_path_prob:

    Create a path probability matrix viterbi[N,T]
    for each state j from 1 to N:
        viterbi[j, 1] = pi[j] * sol(O[1], j)
        backpointers[j, 1] = 0

    for each time step t from 2 to T:
        for each state j from 1 to N:
            viterbi[j, t] = max over i of (viterbi[i, t-1] * tr_prob[i, j] * sol(O[t], j))
            backpointers[j, t] = argmax over i of (viterbi[i, t-1] * tr_prob[i, j] * sol(O[t], j))
    
    best_path_prob = max over i of (viterbi[i, T])
    best_path_ptr = argmax over i of (viterbi[i, T])

    best_path = follow_path(best_path_ptr)
    return best_path, best_path_prob

```

**A small intuition example:** imagine just two hidden states, RAINY and SUNNY, and observations of whether a friend carries an UMBRELLA or not each day. If you observe umbrella, no umbrella, umbrella across three days, Viterbi doesn't check all $2^3 = 8$ possible weather sequences individually — at each day, for each weather state, it keeps only the single best way of having arrived there given yesterday's best scores, and by day 3 it can read off the most likely sequence of weather that explains the umbrellas without ever exploring the full tree of possibilities.

### Learning
#### Supervised Training
Given labelled training data, the method `HiddenMarkovModel.train_supervised()` computes the following, where $C(x)$ is the number of times $x$ occurs in the training data:

$\pi$, the initial probability distribution. $\pi_i = P(q_1 = i)$ is given by counting how many sequences start in state $i$, and dividing by the total number of sequences $S$, for each state $i$. (Strictly, $S$ only counts sequences whose first state is in $Q$; a sequence starting with a skipped label, like punctuation, isn't counted.)
$$
\pi_i = \frac{C(q_1 = i)}{S}
$$

$A$, the transition probability matrix. $a_{ij} = P(q_t = j \mid q_{t-1} = i)$ is given by counting how many times state $i$ is immediately followed by state $j$, and dividing by the total number of transitions out of state $i$, for each pair of states $i, j$.
$$
a_{ij} = \frac{C(i \to j)}{\sum_{s=1}^{N} C(i \to s)}
$$

$B$, the observation likelihoods matrix. $b_j(o) = P(o \mid q_j)$, for each observation $o$ in the vocabulary $V$ of $M$ possible observations, is given by counting every state/observation pair, and dividing by the total number of observations emitted by state $j$. 

*Note that the matrix $B$ is smoothed by adding $k$ to every count (and $kM$ to each denominator, so each row still sums to 1), so that every observation has some minuscule probability in every state. (A probability of 0 would rule a state out entirely at that step of Viterbi's algorithm, just because that word never happened to appear with that state in training.)*
$$
b_j(o) = \frac{C(q_j, o) + k}{C(q_j) + kM}
$$
#### Unsupervised Training
Currently unimplemented, since the external problem (Text to speech synthesis) utilizes labelled data - If I end up having time, as an employed college student 💀 I would love to implement unsupervised training, since it seems like a fascinating problem to understand.