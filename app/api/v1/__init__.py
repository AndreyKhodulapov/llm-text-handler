from starlette.types import Scope

V1_PREFIX = "/v1"


def is_v1_request(scope: Scope) -> bool:
    path = scope["path"].removeprefix(scope.get("root_path", ""))
    return path == V1_PREFIX or path.startswith(V1_PREFIX + "/")
