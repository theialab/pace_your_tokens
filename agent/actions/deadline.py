"""Bound every port read by the caller's deadline.

`a11.get_deadline` reads the ``x-a11-deadline`` header as an absolute time. `remaining`
converts it to the duration accepted by `a11.AsyncNode.timeout`. An absent header produces an
infinite duration.

An unbounded read waits while its input remains open and empty. Apply the caller's deadline at
the port read:

```python
request = await action["request"].consume(LookRequest, timeout=remaining(action))

node = action["control_events"]
node.set_expected_types("", control.WalkCommand)
events = [event async for event in node.iter_with_deadline(a11.get_deadline(action))]
```

`iter_with_deadline` takes the absolute deadline and bounds the complete stream read.
"""

from __future__ import annotations

import a11


def remaining(action: a11.Action) -> a11.Duration:
    """What is left of ``action``'s deadline, and infinite where it set none.

    A deadline already passed returns zero, so the read fails immediately.
    """
    deadline = a11.get_deadline(action)
    if deadline == a11.infinite_future():
        return a11.infinite_duration()
    return max(deadline - a11.now(), a11.zero_duration())
