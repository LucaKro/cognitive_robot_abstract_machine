Draft PR #175 (label bug; bug-fix + api-break to set upstream): Door.entry_way hangs from the
door's parent via IsPartWholeRelationship.mounts_part_on_parent_of_whole; Door._mount_strategy
moves it along unless it sits in a wall. Pushed as ffcd7a6. 8 tests in test_specifications /
test_semantic_annotations fail with and without the change (pre-existing).
Open: no session link in the PR description; repo .venv stale, tests run in warsaw_env.
