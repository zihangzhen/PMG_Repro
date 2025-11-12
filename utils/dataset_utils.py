# Helper function to resolve path placeholders
def resolve_path(path_str, config):
    if isinstance(path_str, str) and '{' in path_str:
        # Extract paths section for placeholder resolution
        paths = config.get('paths', {})
        try:
            return path_str.format(**paths)
        except KeyError as e:
            print(f"Warning: Could not resolve placeholder {e} in path: {path_str}")
            return path_str
    return path_str