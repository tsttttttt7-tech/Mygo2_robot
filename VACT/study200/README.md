# Study of 200 online methods

What is in here was **pushed before the new recordings were opened**. Only their file names were read, and the check sum of the zip file was
taken (`frozen.json`, `zip_sha256`). The time of the push proves the order.

* `frozen.json`: rules of the ranking, all methods with their settings and their score on the old recordings, what was left out and why
* `core.py`: rules, truth, scores, choice of settings. `registry.py`: all candidates in one list
* `taught.py`, `taught_list.py`: classifiers that learn from marked recordings. `more.py`, `sounds.py`: more border finders, clusterers, sound descriptions.
  The methods of the first comparison are in `../comparison/`
* `check_taught.py`, `check_all.py`: function tests. A method that cannot solve an easy artificial task is not listed
* `check_online.py`: every recording is cut off in the middle, and everything runs again. If a label before the cut changes, the method looked ahead
* `tune200.py`: 24 tries for everybody. `rank200.py`: freeze, and the final ranking. `blind.py`: the test on the new recordings
* `../known_tissues.py`, `../teach.py`, `vact_hear.py`, `vact2.py`: VACT 2 and how it is tested (exactly the code of the app)

The recordings and the rest of the app are not in this public repository.
