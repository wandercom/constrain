# Cross-repository advisory work groups

Constrain 0.6.5 already accepts a caller-provided component map. A map can
use repository-qualified component IDs to cover multiple repositories or
independent components of the same repository. This example is entirely
fabricated: repo-a, repo-b, owners and resources are not actual assignments.

Run with Constrain 0.6.5 installed:

```sh
python -m constrain.work_groups component-map.yaml proposed-tasks.yaml
```

The expected advisory groups are:

1. `repo-a:api-tests`, `repo-a:ui-copy`, and `repo-b:docs`
2. `repo-a:package-metadata`
3. `repo-b:package`

The first group contains distinct components in the same repository and a
component in another repository. The later packaging tasks declare the same
write-resource ID, so they must not be placed in one group. Their explicit
prerequisites also constrain the proposed order. The unmapped component is
held as `unknown-component`.

Human-supplied ownership annotations explain responsibility but are not
validated or granted by this planner. Use a declared component map and
shared-resource vocabulary from the actual owners; never derive permission,
current worker activity, or completion from an ID or a proposed group. Unknown
or unverified dependencies and resource declarations need owner clarification
before treating a group as useful real planning evidence. The output is
advisory only, with `execution_authorized: false`; it never schedules work.
