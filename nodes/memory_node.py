from agent.memory_utils import record_to_memory_items


def run_memory_node(state):
    memory_raw = list(state.get('memory_raw', []))
    memory_list = list(state.get('memory_list', []))
    pending_tool_records = list(state.get('pending_tool_records', []))

    for record in pending_tool_records:
        raw_ref = len(memory_raw)
        memory_raw.append(record)
        memory_list.extend(record_to_memory_items(record, raw_ref))

    return {
        'memory_raw': memory_raw,
        'memory_list': memory_list,
        'pending_tool_records': [],
    }
