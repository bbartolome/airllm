import sys
import unittest
from types import SimpleNamespace
from unittest import mock

from transformers import AutoConfig

from ..airllm.auto_model import AutoModel
from ..airllm.auto_model import ARCH_OVERRIDES

#sys.path.insert(0, '../airllm')

# The architecture that each repo id reports in its config.json (config.architectures[0]).
REPO_ARCHITECTURE = {
    'garage-bAInd/Platypus2-7B': 'LlamaForCausalLM',
    'Qwen/Qwen-7B': 'QWenLMHeadModel',
    'internlm/internlm-chat-7b': 'InternLMForCausalLM',
    'THUDM/chatglm3-6b-base': 'ChatGLMModel',
    'baichuan-inc/Baichuan2-7B-Base': 'BaichuanForCausalLM',
    'mistralai/Mistral-7B-Instruct-v0.1': 'MistralForCausalLM',
    'mistralai/Mixtral-8x7B-v0.1': 'MixtralForCausalLM',
}


def _config_for_repo(repo_id, *args, **kwargs):
    # Replaces the Hub call. get_architecture runs unchanged on the config it gets back.
    return SimpleNamespace(architectures=[REPO_ARCHITECTURE[repo_id]])


class TestAutoModel(unittest.TestCase):
    def setUp(self):
        pass
    def tearDown(self):
        pass

    def test_auto_model_should_return_correct_model(self):
        mapping_dict = {
            'garage-bAInd/Platypus2-7B': 'AirLLMBaseModel',
            'Qwen/Qwen-7B': 'AirLLMQWen',
            'internlm/internlm-chat-7b': 'AirLLMInternLM',
            'THUDM/chatglm3-6b-base': 'AirLLMChatGLM',
            'baichuan-inc/Baichuan2-7B-Base': 'AirLLMBaichuan',
            'mistralai/Mistral-7B-Instruct-v0.1': 'AirLLMBaseModel',
            'mistralai/Mixtral-8x7B-v0.1': 'AirLLMBaseModel'
        }

        with mock.patch.object(AutoConfig, "from_pretrained", side_effect=_config_for_repo):
            for k,v in mapping_dict.items():
                module, cls = AutoModel.get_module_class(k)
                self.assertEqual(cls, v, f"expecting {v} for {k}")

    def test_empty_architecture_list_uses_base_model(self):
        with mock.patch.object(AutoConfig, "from_pretrained",
                               return_value=SimpleNamespace(architectures=[])):
            self.assertEqual(AutoModel.get_architecture("org/no-arch"), "")
            self.assertEqual(AutoModel.get_module_class("org/no-arch"), ("airllm", "AirLLMBaseModel"))

    def test_override_table_is_used(self):
        with mock.patch.dict(ARCH_OVERRIDES, {"QWenLMHeadModel": "X"}):
            with mock.patch.object(AutoConfig, "from_pretrained",
                                   return_value=SimpleNamespace(architectures=["QWenLMHeadModel"])):
                self.assertEqual(AutoModel.get_module_class("Qwen/Qwen-7B"), ("airllm", "X"))
