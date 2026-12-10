// Licensed to the LF AI & Data foundation under one
// or more contributor license agreements. See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership. The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License. You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Package groupcursor owns one worker's resources for the lifetime of a search RPC.
package groupcursor

import (
	"context"

	"github.com/milvus-io/milvus/pkg/v3/proto/internalpb"
	"github.com/milvus-io/milvus/pkg/v3/proto/viewpb"
)

type key struct{}

// Registration is synchronous with the initial scheduled search. The RPC
// goroutine owns subsequent calls to Next and Close after that task returns.
type Cursor struct {
	Context context.Context
	Initial int64
	End     *viewpb.GroupByPageEnd
	Next    func(int64) (*internalpb.SearchResults, error)
	cleanup []func()
}

func Open(ctx context.Context, quota int64) (context.Context, *Cursor) {
	c := &Cursor{Context: ctx, Initial: quota}
	return context.WithValue(ctx, key{}, c), c
}

func From(ctx context.Context) *Cursor {
	if ctx == nil {
		return nil
	}
	c, _ := ctx.Value(key{}).(*Cursor)
	return c
}

func (c *Cursor) Defer(f func()) { c.cleanup = append(c.cleanup, f) }

func (c *Cursor) Close() {
	for i := len(c.cleanup) - 1; i >= 0; i-- {
		c.cleanup[i]()
	}
	c.cleanup = nil
	c.Next = nil
}
