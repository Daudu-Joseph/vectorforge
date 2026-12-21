# Direct object retrieval

`ObjectStore::get` still reads and checks the whole segment that holds one object. `ObjectStore::get_direct` reads the 20-byte header and one fixed-width record at `20 + ordinal × (32 + 4 × dimension)`. It checks that object's stored content id and recomputed SHA-256. It does not check the segment trailer or any other object.

`put_batch` still hashes every supplied vector. Existing ids are grouped by segment. Each required segment is read and fully verified once, then the supplied bits are compared. A failed check publishes nothing. A batch of only known payloads creates no segment. New payloads stay in first-seen order.

The test counters are operation counts. A whole-segment read is one buffer whose length is the file. A direct read's logical length is 20 plus one record. Those lengths are not disk-traffic measurements.

On the Ticket 14 full-input trial, version 2 of 2,000 records at dimension 128 spent 38.5 s in `put_batch` when every row was sent again, and 14.2 ms when only the 100 new rows were sent. The cause in that revision was one whole-segment `get` per existing object: each call reread the file, hashed the segment, and hashed every object in it. This change removes that repeated read. It has not been timed. The 38.5 s figure is the baseline, not a result for `get_direct`.
