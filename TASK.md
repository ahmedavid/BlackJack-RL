# Reinforcement Learning BlackJack Player

This project is about a self-learning BlackJack player based on Reinforcement Learning methods. The foundations of Reinforcement Learning are described in [2]. Basic concepts of the BlackJack card game, various rule variations, and card counting methods can be found in [3].

Upload your personal deliverable via the eLearning platform. The code should be structured in such a way that it can be executed without modification. So please include a readme file.

---

## Task P3.1

Realize a Reinforcement Learning implementation of a self-learning BlackJack player in a programming language of your choice. This implementation provides the basis for the paper from Task P3.2.

It shall learn optimal policies for at least the following scenarios:

1. The **Basic Strategy** from [3].
2. The **Complete Point-Count System** from [3] including an adjustment of the player's bet.
3. In addition to the basic rules, **two rule variations** of your choice shall be examined for their influence on the strategies from (1.) and (2.).
4. Consider **improving the system** from (2.) to be able to achieve higher profits on average.
   - Your system does not need to be suitable for humans. It may therefore be relatively complicated, e.g., with respect to card counting.

> What profit can be expected for the different scenarios in a greedy evaluation of your approaches?

### Deliverable

The commented source code of your implementation and all log files that contributed to the results in Task P3.2. **Do not use an external Reinforcement Learning framework.**

---

## Task P3.2

Prepare a research paper using the official IEEE conference template from [1] (format A4). Use either the LaTeX or the Overleaf template. Do not use Microsoft Word with the IEEE Word template for the paper. The maximum length of the paper is **6 pages**.

### Paper Structure

Make sure your paper has an appropriate structure and outline. An appropriate structure might look like this:

- **Abstract** — One-paragraph summary of the paper providing a short overview.
- **Introduction** — What is the topic and why is it worth studying? Describes the topic under investigation, summarizes or discusses relevant prior research, identifies open questions and problems, and provides an overview of the research described in greater detail in the sections to follow.
- **Description of Reinforcement Learning Player** — What did you do? Details how the work was performed, featuring a description of the methods involved. Should be sufficiently detailed for another researcher to reproduce your work. Address the theoretical background of your specific problem solutions for the task at hand.
- **Experiments and Evaluation** — How well does it work? The evaluation must show that your implementation works correctly. Use appropriate datasets to represent specific properties of the algorithm and discuss them.
- **Conclusion** — A brief summary and outlook of questions to be explored in the future.
- **References** — List of articles, books, etc. cited in the paper.

### Scientific Questions

The practical part from Task P3.1 focuses on different aspects from the application point of view. The paper should integrate these findings. Among other things, the following scientific questions arise:

- How do the different learning algorithms behave for the task at hand? Which learning methods have specific advantages and disadvantages here?
- Can you estimate the size of the state-action space for your implementation? Can one expect to achieve stable estimates Q(·, ·)? If not, how do you deal with this?
- Can you explain why the rule changes you decided to make led to the policy changes you observed?
- Can you show that your learned profit estimates are correct?

### Deliverable

A PDF version of your paper.

---

## References

1. IEEE Paper Template. https://www.ieee.org/conferences/publishing/templates.html
2. Richard S. Sutton and Andrew G. Barto. *Reinforcement Learning: An Introduction*. MIT Press, Cambridge, MA, 2nd edition, 2018.
3. Edward O. Thorp. *Beat the Dealer*. Vintage, New York, 1966.
