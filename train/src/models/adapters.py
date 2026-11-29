
class ModelAdapter:

    def forward(self, model, batch):
        raise NotImplementedError


class HFModelAdapter(ModelAdapter):

    def forward(self, model, batch):

        output = model(input_ids=batch['input_ids'], attention_mask=batch['attention_mask'])

        logits = output.logits.float().squeeze(1)

        return logits


class RNNAdapter(ModelAdapter):

    def forward(self, model, batch):

        logits = model(batch['input_ids'])

        return logits
        

