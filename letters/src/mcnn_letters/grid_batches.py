"""Balanced batches of scans, reviewed rasters, and grid drawings."""

import torch


@torch.no_grad()
def output_gaps(model, images, labels):
    """Measure the true class against its strongest rival in integer output scores."""
    model.eval()
    outputs = torch.cat([model(batch) for batch in images.split(512)])
    indices = labels[:, None]
    true = outputs.gather(1, indices).squeeze(1)
    rivals = outputs.scatter(1, indices, -1).amax(1)
    return true - rivals


class GridBatches:
    def __init__(self, data, model, *, batch_size, grid_count, seed):
        self.scan = data["splits"]["training_scan"]
        self.review = data["splits"]["training_review"]
        self.grid = data["grid_sources"]
        self.grid_count = grid_count
        self.review_count = min(max(1, round(batch_size / 32)), batch_size - grid_count - 1)
        if not len(self.review["labels"]):
            self.review_count = 0
        self.scan_count = batch_size - grid_count - self.review_count
        gaps = output_gaps(model, self.grid["originals"], self.grid["labels"])
        # Each prompt has a single base vote split between its saved widths.
        # Difficult views get up to three times their share.
        self.grid_weights = self.grid["prompt_weights"] * (1 + (gaps <= 1).float() + (gaps <= 0).float())
        self.review_weights = torch.ones(len(self.review["labels"]))
        self.scan_rng = torch.Generator().manual_seed(seed)
        self.grid_rng = torch.Generator().manual_seed(seed + 128)
        self.review_rng = torch.Generator().manual_seed(seed + 256)

    def _views(self, pool, sources):
        images, starts, counts = pool
        offset = (torch.rand(len(sources), generator=self.grid_rng) * counts[sources]).long()
        return images[starts[sources] + offset]

    def draw(self):
        scanned = torch.randint(len(self.scan["labels"]), (self.scan_count,), generator=self.scan_rng)
        sources = torch.multinomial(self.grid_weights, self.grid_count, replacement=True, generator=self.grid_rng)
        drawings = self._views(self.grid["positions"], sources)
        has_shape = torch.rand(self.grid_count, generator=self.grid_rng) < .5
        drawings[has_shape] = self._views(self.grid["shapes"], sources[has_shape])
        images = [self.scan["images"][scanned]]
        labels = [self.scan["labels"][scanned]]
        if self.review_count:
            reviewed = torch.multinomial(
                self.review_weights, self.review_count, replacement=True, generator=self.review_rng
            )
            images.append(self.review["images"][reviewed])
            labels.append(self.review["labels"][reviewed])
        images.append(drawings)
        labels.append(self.grid["labels"][sources])
        return torch.cat(images), torch.cat(labels)
