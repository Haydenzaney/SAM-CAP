"""Logging during training."""

import datetime
import logging
import os

from tensorboardX import SummaryWriter


class Logger:
    """Write training arguments, messages, and TensorBoard scalars."""

    @classmethod
    def initialize(cls, args, training=True):
        logtime = datetime.datetime.now().strftime('_%m%d_%H%M%S')
        logpath = args.logpath or logtime

        cls.logpath = logpath
        os.makedirs(cls.logpath, exist_ok=True)

        logging.basicConfig(
            filemode='w',
            filename=os.path.join(cls.logpath, 'log.txt'),
            level=logging.INFO,
            format='%(message)s',
            datefmt='%m-%d %H:%M:%S',
        )

        console = logging.StreamHandler()
        console.setLevel(logging.INFO)
        console.setFormatter(logging.Formatter('%(message)s'))
        logging.getLogger('').addHandler(console)

        cls.tbd_writer = SummaryWriter(os.path.join(cls.logpath, 'tbd/runs'))

        logging.info('\n:==================== Start =====================')
        for arg_key in args.__dict__:
            logging.info('| %20s: %-24s' % (arg_key, str(args.__dict__[arg_key])))
        logging.info(':================================================\n')

    @classmethod
    def info(cls, msg):
        logging.info(msg)
