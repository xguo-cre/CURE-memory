import unittest
from types import SimpleNamespace

try:
    from langchain.messages import AIMessage
    from agent.frame import Agent
    _IMPORT_ERROR = None
except Exception as exc:  # pragma: no cover - environment dependent
    AIMessage = None  # type: ignore[assignment]
    Agent = None  # type: ignore[assignment]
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

    def test_web_search_updates_memory_across_multiple_calls_without_cache(self):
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
        self.assertEqual(len(first_tool_output['pending_tool_records']), 1)
        self.assertIsNone(first_tool_output['pending_tool_records'][0]['cache_key'])
        self.assertFalse(first_tool_output['agent_messages'][0].additional_kwargs['cache_hit'])

        first_memory_output = agent.memory_node({**first_state, **first_tool_output, 'memory_text': ''})
        self.assertIn('Web search: First answer about PEEP.', first_memory_output['memory_text'])

        second_state = {
            'agent_messages': [AIMessage(content='', tool_calls=[{
                'name': 'web_search',
                'id': 'call-2',
                'args': {'query': 'what does peep change'},
            }])],
            'tool_cache': first_tool_output['tool_cache'],
            'tool_modalities': ['general'],
            'memory_text': first_memory_output['memory_text'],
        }
        second_tool_output = agent.tool_call_node(second_state)
        second_memory_output = agent.memory_node({**second_state, **second_tool_output})

        self.assertIn('Web search: First answer about PEEP.', second_memory_output['memory_text'])
        self.assertIn('Web search: Second answer about preload.', second_memory_output['memory_text'])
        self.assertEqual(second_memory_output['pending_tool_records'], [])


if __name__ == '__main__':
    unittest.main()
