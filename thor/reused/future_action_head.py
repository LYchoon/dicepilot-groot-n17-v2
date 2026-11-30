"""Install narrow adaptations on the pinned native GR00T action-head methods."""
import inspect
import textwrap
import types


def replace_once(source,old,new):
    if source.count(old)!=1:
        raise RuntimeError(f'Native GR00T source changed: {old}')
    return source.replace(old,new)


def patch_sources(forward,inference):
    concatenate='sa_embs = torch.cat((state_features, action_features), dim=1)'
    add_queries=concatenate+'''
    native_count=sa_embs.shape[1]
    queries=self.future_tokens(sa_embs.shape[0],sa_embs.dtype)
    sa_embs=torch.cat((sa_embs,queries),dim=1)'''
    forward=replace_once(forward,concatenate,add_queries)
    forward=replace_once(forward,'    vl_attn_mask = backbone_output.backbone_attention_mask',
        '''    if hidden_attention_mask is not None:
        hidden_attention_mask=torch.cat((hidden_attention_mask,
            torch.ones((sa_embs.shape[0],196),dtype=torch.bool,device=device)),dim=1)
    vl_attn_mask = backbone_output.backbone_attention_mask''')
    assert forward.count('model_output, _ = self.model(')==2
    forward=forward.replace('model_output, _ = self.model(','model_output, all_hidden = self.model(')
    forward=replace_once(forward,'pred = self.action_decoder(model_output, embodiment_id)',
        'pred = self.action_decoder(model_output[:,state_features.shape[1]:native_count], embodiment_id)')
    forward=replace_once(forward,'pred_actions = pred[:, -actions.shape[1] :]','pred_actions = pred')
    forward=replace_once(forward,'"loss": loss,','"loss": loss,\n        "future_hidden": all_hidden[16][:,native_count:],')
    add_inference=concatenate+'''
        native_count=sa_embs.shape[1]
        queries=self.future_tokens(sa_embs.shape[0],sa_embs.dtype)
        sa_embs=torch.cat((sa_embs,queries),dim=1)'''
    inference=replace_once(inference,concatenate,add_inference)
    inference=replace_once(inference,'    # Run denoising steps.',
        '''    if hidden_attention_mask is not None:
        hidden_attention_mask=torch.cat((hidden_attention_mask,
            torch.ones((batch_size,196),dtype=torch.bool,device=device)),dim=1)
    # Run denoising steps.''')
    inference=replace_once(inference,'pred = self.action_decoder(model_output, embodiment_id)',
        'pred = self.action_decoder(model_output[:,state_features.shape[1]:native_count], embodiment_id)')
    inference=replace_once(inference,'pred_velocity = pred[:, -self.action_horizon :]','pred_velocity = pred')
    return forward,inference


def install(head):
    from future_tokens import FutureHeads,FutureTokens
    if hasattr(head,'future_tokens'):
        raise RuntimeError('Future head already installed')
    width=head.input_embedding_dim
    assert width==1536 and head.action_horizon==40
    device=next(head.parameters()).device
    head.future_tokens=FutureTokens(width).to(device)
    head.future_heads=FutureHeads(width).to(device)
    head.config.strict_vl_padding_mask=True
    from torch import nn
    head.mask_vl_padding=not isinstance(head.vl_self_attention,nn.Identity)
    if head.mask_vl_padding:
        assert not head.vl_self_attention.config.positional_embeddings
    module=inspect.getmodule(type(head))
    forward,inference=patch_sources(
        textwrap.dedent(inspect.getsource(type(head).forward)),
        textwrap.dedent(inspect.getsource(type(head).get_action_with_features)))
    namespace=dict(vars(module))
    exec(compile(forward,'future_action_head.forward','exec'),namespace)
    exec(compile(inference,'future_action_head.inference','exec'),namespace)
    head.forward=types.MethodType(namespace['forward'],head)
    head.get_action_with_features=types.MethodType(namespace['get_action_with_features'],head)
    return head
