import unittest
from types import SimpleNamespace

try:
    from langchain.messages import AIMessage
    from agent.frame import Agent
    from agent.memory_utils import render_judge_memory_text
    _IMPORT_ERROR = None
except Exception as exc:  # pragma: no cover - environment dependent
    AIMessage = None  # type: ignore[assignment]
    Agent = None  # type: ignore[assignment]
    render_judge_memory_text = None  # type: ignore[assignment]
    _IMPORT_ERROR = exc


class DummyTool:
    def __init__(self, outputs):
        self.outputs = list(outputs)

    def invoke(self, args):
        if not self.outputs:
            raise AssertionError('No more dummy outputs configured')
        return self.outputs.pop(0)


@unittest.skipIf(_IMPORT_ERROR is not None, f'langgraph tool-memory test dependencies unavailable: {_IMPORT_ERROR}')
class ToolMemoryFlowTest(unittest.TestCase):
    def _build_agent(self, tools):
        agent = Agent.__new__(Agent)
        agent.args = SimpleNamespace(memory=True)
        agent.agent_tools = tools
        return agent

    def test_web_search_updates_memory_raw_and_list_without_cache(self):
        agent = self._build_agent({
            'web_search': DummyTool([
                ({'answer': 'First answer about PEEP.'}, {'status': 'success'}),
                ({'answer': 'Second answer about preload.'}, {'status': 'success'}),
            ])
        })

        first_state = {
            'agent_messages': [AIMessage(content='', tool_calls=[{
                'name': 'web_search',
                'id': 'call-1',
                'args': {'query': 'what does peep change'},
            }])],
            'tool_cache': {},
            'tool_modalities': ['general'],
        }
        first_tool_output = agent.tool_call_node(first_state)
        self.assertEqual(first_tool_output['pending_tool_records'], [{
            'source': 'web_search',
            'raw': {'answer': 'First answer about PEEP.'},
        }])

        first_memory_output = agent.memory_node({
            **first_state,
            **first_tool_output,
            'memory_raw': [],
            'memory_list': [],
            'advises': [],
        })
        self.assertEqual(first_memory_output['memory_raw'][0]['source'], 'web_search')
        self.assertEqual(first_memory_output['memory_list'][0]['text'], 'First answer about PEEP.')
        self.assertEqual(first_memory_output['memory_next'], 'agent_judge_node')

        second_state = {
            'agent_messages': [AIMessage(content='', tool_calls=[{
                'name': 'web_search',
                'id': 'call-2',
                'args': {'query': 'what does peep change'},
            }])],
            'tool_cache': first_tool_output['tool_cache'],
            'tool_modalities': ['general'],
        }
        second_tool_output = agent.tool_call_node(second_state)
        second_memory_output = agent.memory_node({
            **second_state,
            **second_tool_output,
            'memory_raw': first_memory_output['memory_raw'],
            'memory_list': first_memory_output['memory_list'],
            'advises': [],
        })

        rendered = render_judge_memory_text(second_memory_output['memory_list'])
        self.assertIn('[Tool: web_search] First answer about PEEP.', rendered)
        self.assertIn('[Tool: web_search] Second answer about preload.', rendered)
        self.assertEqual(second_memory_output['pending_tool_records'], [])


if __name__ == '__main__':
    unittest.main()
