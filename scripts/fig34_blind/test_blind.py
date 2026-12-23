"""Run with python scripts/fig34_blind/test_blind.py. Never connects to the API."""
import base64
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

import predict
import prepare
import score


def fake_data(task):
    for i in range(8):
        for j in range(4):
            yield 'train', i*4+j, i, Image.new('RGB', (28, 28), (i, j, 33))
    for i in range(8):
        yield 'test', i, i, Image.new('RGB', (28, 28), (i, 50, 33))
    yield 'test', 8, 0, Image.new('RGB', (28, 28), (0, 0, 33))


class Pilot(unittest.TestCase):
    def test_workflow(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)/'trial'
            dest = Path(d)/'output'
            with patch.object(prepare, 'load', fake_data):
                prepare.prepare('blood', root, 0, [1, 3], 42)
            key = json.loads((root/'private/key.json').read_text())
            self.assertEqual(key['excluded'], [[8, 'train overlap']])
            self.assertEqual(key['audit']['support'], dict(zero=0, few1=8, few3=24, full=32))
            seen = []

            def fake_send(raw):
                self.assertNotIn(b'.png', raw)
                self.assertNotIn(b'source_index', raw)
                payload = json.loads(raw)
                self.assertFalse(payload['store'])
                self.assertEqual(payload['tools'], [])
                parts = payload['input'][0]['content']
                if len(seen) < 8:
                    self.assertEqual(len(parts), 3)
                im = Image.open(io.BytesIO(base64.b64decode(parts[-1]['image_url'].split(',')[1])))
                self.assertFalse(im.info)
                r, g, _ = im.getpixel((0, 0))
                self.assertEqual(g, 50)
                seen.append(r)
                msg = json.dumps({'label': key['labels'][r]})
                return dict(status='completed', id=str(len(seen)), model='mock',
                            output=[dict(type='message', content=[dict(type='output_text', text=msg)])])

            with patch.object(predict, 'send', fake_send), patch.dict(os.environ, OPENAI_API_KEY='mock'):
                predict.run(root/'public', dest)
                self.assertFalse(seen)
                predict.run(root/'public', dest, live=True)
                self.assertEqual(len(seen), 1)
                with self.assertRaisesRegex(ValueError, 'Incomplete'):
                    score.score(root, dest)
                predict.run(root/'public', dest, limit=32, live=True)
                self.assertEqual(seen, seen[:8]*4)
                self.assertEqual(len(seen), 32)
                results = score.score(root, dest)['results']
                for stats in results.values():
                    self.assertEqual(stats['balanced_accuracy'], 1)
                    self.assertEqual(stats['macro_f1'], 1)
                with self.assertRaisesRegex(ValueError, 'changed'):
                    predict.run(root/'public', dest, model='other', live=True)

    def test_refusal(self):
        with self.assertRaises(ValueError):
            predict.parse(dict(status='completed', output=[dict(type='message',
                          content=[dict(type='refusal')])]), ['A'])


if __name__ == '__main__':
    unittest.main()
