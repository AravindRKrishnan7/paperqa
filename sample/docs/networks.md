# Computer Networks notes

The OSI reference model has seven layers: physical, data link, network, transport, session, presentation and application. The network layer is responsible for routing packets between different networks. The transport layer provides end-to-end delivery between processes.

TCP is a connection-oriented protocol. It sets up a connection using a three-way handshake: the client sends SYN, the server replies with SYN-ACK, and the client sends ACK. TCP guarantees ordered and reliable delivery using sequence numbers, acknowledgements and retransmission. The minimum TCP header size is 20 bytes.

UDP is a connectionless protocol. It does not guarantee delivery or ordering, but it has low overhead because its header is only 8 bytes. UDP is used for live streaming, voice calls and DNS queries, where speed matters more than reliability.
